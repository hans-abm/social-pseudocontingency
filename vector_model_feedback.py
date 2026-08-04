import numpy as np
import pandas as pd
import networkx as nx
import random

# Patch encoding: HT=0, HN=1, UT=2, UN=3
_PATCH_INDEX = {'HT': 0, 'HN': 1, 'UT': 2, 'UN': 3}
_IS_H = np.array([1, 1, 0, 0], dtype=np.int32)  # indexed by patch type
_IS_T = np.array([1, 0, 1, 0], dtype=np.int32)


class _DataCollector:
    def __init__(self, model):
        self._model = model
        self._snapshots = []  # list of DataFrames, one per collected step

    def collect(self):
        m = self._model
        self._snapshots.append(pd.DataFrame({
            'step': m.current_step,
            'id': np.arange(m.N),
            'ht': m.ht_belief.copy(),
            'ed': m.education,
            'BMI': m.BMI.copy(),
            'H_social': m.H_social.copy(),
        }))

    def get_agent_vars_dataframe(self):
        if not self._snapshots:
            return None
        df = pd.concat(self._snapshots, ignore_index=True)
        # If only one step was collected, drop the step column to stay
        # backward-compatible with callers that expect id/ht/ed/BMI only.
        if df['step'].nunique() == 1:
            return df.drop(columns='step')
        return df


class LearningModel:
    """
    Vectorized (NumPy-only) reimplementation of paper_2/model.py.
    All N agents are processed as array operations per step — no Mesa, no per-agent loops.
    """

    def __init__(
        self,
        N=1046,
        width=100,
        height=None,
        env_type='education',
        network_type='homophily',
        h_factor=10,
        seed=None,
        beta=1.0,
        taste_signal=0.8,
        health_signal=None,        # None → per-agent from intent scores; float → uniform override
        alpha=0.5,
        healthy_food=None,         # None → use hardcoded education-based mapping; float → P(H) for edu=1
        tasty_food=None,           # None → 0.80 (hardcoded default); float → P(T) uniform across env
        fraction=0,
        intervention_type='none',  # 'none' | 'alteration' | 'segmentation' | 'individual' | 'induction'
        collect_every=None,        # None → collect only at step 200; int → collect every n steps
        diet_feedback=1.0,         # gain: how strongly ht_belief drift pulls H_social from baseline; 0 → static (one-hop) baseline behavior
    ):
        self.collect_every = collect_every
        self.diet_feedback = diet_feedback
        self.intervention_type = intervention_type
        self.N = N
        self.width = width
        self.env_type = env_type
        self.network_type = network_type
        self.h_factor = h_factor
        self.beta = beta
        self.taste_signal = taste_signal
        self.health_signal = health_signal
        self.alpha = alpha
        self.healthy_food = healthy_food
        self.tasty_food = tasty_food
        self.fraction = fraction
        self.current_step = 0
        self.seed = seed

        self.rng = np.random.default_rng(seed)
        if seed is not None:
            random.seed(seed)

        self._load_agents()
        self.patch_grid = self._build_patch_grid()
        self.social_network = self._create_social_network()
        self.neighbor_ids, self.neighbor_counts = self._build_neighbor_arrays()

        _dispatch = {
            'alteration':   self._intervention_alteration,
            'segmentation': self._intervention_segmentation,
            'individual':   self._intervention_individual,
            'induction':    self._intervention_induction,
        }
        if self.intervention_type in _dispatch and self.fraction > 0:
            _dispatch[self.intervention_type]()

        # Anchor for the belief -> diet-score feedback loop, captured after
        # interventions so an intervention's H_social boost becomes the new
        # equilibrium that belief drift moves around (see step()).
        self.H_social_baseline = self.H_social.copy()

        self.datacollector = _DataCollector(self)

    # ------------------------------------------------------------------ init

    def _load_agents(self):
        df = pd.read_csv('/Users/jiri/Code/ABM/health-taste-belief/data/finaldf.csv').iloc[:self.N]

        self.ht_belief = df['ht'].to_numpy(dtype=float)
        self.ht_belief_baseline = self.ht_belief.copy()
        self.education = df['ed'].to_numpy(dtype=np.int32)
        self.BMI = df['BMI'].to_numpy(dtype=float)
        self.BMI_baseline = self.BMI.copy()
        self.height = df['height'].to_numpy(dtype=float)
        self.weight = df['weight'].to_numpy(dtype=float)

        veg = df['veg_int'].to_numpy(dtype=float)
        fruit = df['fruit_int'].to_numpy(dtype=float)
        vol = df['volkorn_int'].to_numpy(dtype=float)
        health_score = (veg + fruit + vol) / 3.0
        
        if self.health_signal is None:
            self.H_social = np.clip((health_score - 1.0) / 6.0, 0.01, 0.99)
        else:
            self.H_social = np.full(self.N, self.health_signal)
        self.T_social = np.full(self.N, self.taste_signal)

        # Agent x positions (start at 0, advance each step)
        self.x_pos = np.zeros(self.N, dtype=np.int32)

        # Food observation accumulators
        self.food_H = np.zeros(self.N, dtype=np.int32)
        self.food_T = np.zeros(self.N, dtype=np.int32)
        self.food_n = np.zeros(self.N, dtype=np.int32)
        self.joint_counts = np.zeros((self.N, 4), dtype=np.int32)

        # Social interaction accumulators
        self.social_H = np.zeros(self.N, dtype=np.int32)
        self.social_T = np.zeros(self.N, dtype=np.int32)
        self.social_K = np.zeros(self.N, dtype=np.int32)
        self.inducted = np.zeros(self.N, dtype=bool)

    # ------------------------------------------------------------------ food env

    def _env_proportions(self, env_type, education=None):
        """Return [HT, HN, UT, UN] proportion array."""
        if env_type == 'education':
            if self.healthy_food is None and self.tasty_food is None:
                mapping = {
                    1: np.array([0.16,  0.04,  0.64,  0.16]),
                    2: np.array([0.176, 0.044, 0.624, 0.156]),
                    3: np.array([0.192, 0.048, 0.608, 0.152]),
                }
                return mapping[education]
            # Parameterised: healthy_food sets P(H) flat (no education gradient);
            # P(T) defaults to 0.80 if tasty_food not specified.
            pH = self.healthy_food if self.healthy_food is not None else 0.20 + (education - 1) * 0.02
            pT = self.tasty_food if self.tasty_food is not None else 0.80
            pU = 1.0 - pH
            return np.array([pH * pT, pH * (1 - pT), pU * pT, pU * (1 - pT)])
        table = {
            'balanced':  np.array([0.25, 0.25, 0.25, 0.25]),
            'healthy':   np.array([0.75, 0.05, 0.15, 0.05]),
            'unhealthy': np.array([0.16, 0.04, 0.64, 0.16]),
        }
        if env_type not in table:
            raise ValueError(f"Unknown env_type: {env_type}")
        return table[env_type]

    def _sample_row(self, proportions):
        """Sample one row of `width` patch-type indices from proportions."""
        counts = (proportions * self.width).astype(int)
        remainder = self.width - counts.sum()
        row = np.repeat(np.arange(4), counts)
        if remainder > 0:
            p = proportions / proportions.sum()
            extra = self.rng.choice(4, size=remainder, p=p)
            row = np.concatenate([row, extra])
        self.rng.shuffle(row)
        return row.astype(np.int8)

    def _build_patch_grid(self):
        """Build (N, width) int8 array of patch type indices."""
        grid = np.empty((self.N, self.width), dtype=np.int8)
        if self.env_type == 'education':
            for i in range(self.N):
                grid[i] = self._sample_row(self._env_proportions('education', self.education[i]))
        else:
            props = self._env_proportions(self.env_type)
            for i in range(self.N):
                grid[i] = self._sample_row(props)
        return grid

    # ------------------------------------------------------------------ network

    def _create_social_network(self):
        creators = {
            'random':      self._create_random_network,
            'small-world': self._create_small_world_network,
            'scale-free':  self._create_scale_free_network,
            'homophily':   self._create_homophily_network,
        }
        creator = creators.get(self.network_type)
        if creator is None:
            raise ValueError(f"Unknown network type: {self.network_type}")
        return creator()

    def _create_random_network(self):
        return nx.erdos_renyi_graph(self.N, 0.1, seed=self.seed)

    def _create_small_world_network(self):
        return nx.watts_strogatz_graph(self.N, 4, 0.1, seed=self.seed)

    def _create_scale_free_network(self):
        return nx.barabasi_albert_graph(self.N, 2, seed=self.seed)

    def _create_homophily_network(self):
        initial = 6
        G = nx.complete_graph(initial)
        edu = self.education 

        for new_id in range(initial, self.N):
            nodes = list(G.nodes())
            probs = []
            for eid in nodes:
                hom = 1.0 / (1.0 + self.h_factor * abs(int(edu[new_id]) - int(edu[eid])))
                deg = G.degree(eid)
                probs.append(deg * hom)
            total = sum(probs)
            if total > 0:
                probs = [p / total for p in probs]
                conns = random.choices(nodes, weights=probs, k=2)
                for c in conns:
                    G.add_edge(new_id, c)
        return G

    def _build_neighbor_arrays(self):
        """Convert networkx graph to padded numpy arrays."""
        neighbor_lists = [
            np.array(list(self.social_network.neighbors(i)), dtype=np.int32)
            for i in range(self.N)
        ]
        counts = np.array([len(nl) for nl in neighbor_lists], dtype=np.int32)
        max_deg = int(counts.max()) if counts.max() > 0 else 1
        ids = np.full((self.N, max_deg), -1, dtype=np.int32)
        for i, nl in enumerate(neighbor_lists):
            if len(nl) > 0:
                ids[i, :len(nl)] = nl
        return ids, counts

    # ------------------------------------------------------------------ interventions

    def _low_ed_eligible(self):
        """Indices of agents with education below the maximum group."""
        return np.where(self.education < int(self.education.max()))[0]

    def _qH_target(self):
        """Mean H_social of the highest-education group — the boost target."""
        return float(self.H_social[self.education == int(self.education.max())].mean())

    def _n_selected(self, eligible):
        return max(1, round(self.fraction * len(eligible)))

    def _intervention_alteration(self):
        """Alteration (Valente 2012): add cross-education ties for a fraction of low-ed agents."""
        eligible = self._low_ed_eligible()
        selected = self.rng.choice(eligible, size=min(self._n_selected(eligible), len(eligible)), replace=False)
        for i in selected:
            candidates = np.where(self.education > self.education[i])[0]
            j = int(self.rng.choice(candidates))
            self.social_network.add_edge(int(i), j)
        self.neighbor_ids, self.neighbor_counts = self._build_neighbor_arrays()

    def _intervention_segmentation(self):
        """Segmentation (Valente 2012): boost H_social for a random sample of low-ed agents.
        Counterfactual for individual-based — same fraction, same boost, random selection."""
        eligible = self._low_ed_eligible()
        selected = self.rng.choice(eligible, size=min(self._n_selected(eligible), len(eligible)), replace=False)
        self.H_social[selected] = self._qH_target()

    def _intervention_individual(self):
        """Individual-based / opinion-leader (Valente 2012): boost H_social for the
        top-k highest-degree low-ed agents. Same fraction and boost as segmentation —
        network position is the only difference."""
        eligible = self._low_ed_eligible()
        degrees = np.array([self.social_network.degree(int(i)) for i in eligible])
        top_k = self._n_selected(eligible)
        selected = eligible[np.argsort(degrees)[::-1][:top_k]]
        self.H_social[selected] = self._qH_target()

    def _intervention_induction(self):
        """Induction (Badham): top-k low-ed agents by H_social are amplified to count
        as two neighbors in social accumulation. Selection by content quality (H_social)
        rather than network centrality (degree) as in individual."""
        eligible = self._low_ed_eligible()
        top_k = self._n_selected(eligible)
        selected = eligible[np.argsort(self.H_social[eligible])[::-1][:top_k]]
        self.inducted[selected] = True

    # ------------------------------------------------------------------ step

    def step(self):
        N = self.N
        idx = np.arange(N)

        # 1. Move
        self.x_pos = (self.x_pos + 1) % self.width

        # 2. Observe food patch
        ptypes = self.patch_grid[idx, self.x_pos].astype(np.int32)
        self.food_H += _IS_H[ptypes]
        self.food_T += _IS_T[ptypes]
        self.food_n += 1
        self.joint_counts[idx, ptypes] += 1

        # 3. Social interaction — pick one random neighbor per agent
        counts = self.neighbor_counts
        has_nbr = counts > 0

        safe_counts = np.where(has_nbr, counts, 1)
        rand_idx = (self.rng.random(N) * safe_counts).astype(np.int32)
        rand_idx = np.clip(rand_idx, 0, safe_counts - 1)

        nbr = self.neighbor_ids[idx, rand_idx]        # -1 for isolated agents
        nbr_safe = np.where(has_nbr, nbr, 0)          # clamp to valid index

        h = self.rng.random(N) < self.H_social[nbr_safe]
        t = self.rng.random(N) < self.T_social[nbr_safe]

        nbr_weight = np.where(has_nbr & self.inducted[nbr_safe], 2, 1)
        self.social_H += (has_nbr * h * nbr_weight).astype(np.int32)
        self.social_T += (has_nbr * t * nbr_weight).astype(np.int32)
        self.social_K += (has_nbr * nbr_weight).astype(np.int32)

        # 4. Pseudocontingency products
        safe_n = np.where(self.food_n > 0, self.food_n, 1).astype(float)
        pH_F = self.food_H / safe_n
        pT_F = self.food_T / safe_n
        P_F = np.where(self.food_n > 0, (pH_F - 0.5) * (pT_F - 0.5), 0.0)

        safe_K = np.where(self.social_K > 0, self.social_K, 1).astype(float)
        pH_S = self.social_H / safe_K
        pT_S = self.social_T / safe_K
        P_S = np.where(self.social_K > 0, (pH_S - 0.5) * (pT_S - 0.5), 0.0)

        # 5. Belief update
        phi = 0.5 + P_F + self.beta * P_S
        self.ht_belief = (1.0 - self.alpha) * self.ht_belief + self.alpha * phi
        self.ht_belief = np.clip(self.ht_belief, 0.0, 1.0)

        # 6. BMI update
        delta = self.ht_belief - self.ht_belief_baseline
        self.BMI = np.maximum(self.BMI_baseline - 4.34 * delta, 0.0)
        self.weight = self.BMI * (self.height ** 2)

        # 7. Diet-score feedback: an agent's own belief drift updates the
        # healthy-eating signal it projects to neighbors next step, so
        # influence can propagate beyond one hop.
        if self.diet_feedback != 0:
            self.H_social = np.clip(
                self.H_social_baseline + self.diet_feedback * delta,
                0.01, 0.99,
            )

        self.current_step += 1

        if self.collect_every is not None:
            if self.current_step % self.collect_every == 0:
                self.datacollector.collect()
        elif self.current_step == 200:
            self.datacollector.collect()