from mesa import Agent
import numpy as np


class LearningAgent(Agent):
    """
    Agent that updates a belief B about the health-taste correlation from:
    - Food environment pseudocontingency: P_F = (p_H^F - 0.5)(p_T^F - 0.5)
    - Social environment pseudocontingency: P_S = (p_H^S - 0.5)(p_T^S - 0.5)
    Combined: phi = P_F + beta * P_S
    Belief update (exponential smoothing): B <- (1 - alpha) * B + alpha * phi
    """

    def __init__(
        self,
        unique_id,
        model,
        row,
        ht_belief,
        social_class,
        education,
        age,
        sex,
        BMI,
        height,
        weight,
        veg_int,
        fruit_int,
        vol_int,
    ):
        super().__init__(unique_id, model)
        self.row = row
        self.ptype = None
        self.food_observed = []
        self.neighbors = []  # kept for future use if desired

        # Health-taste belief
        self.ht_belief = ht_belief
        self.ht_belief_baseline = ht_belief

        # ---- Individual characteristics (kept) ----
        self.social_class = social_class
        self.education = education
        self.age = age
        self.sex = sex
        self.BMI = BMI
        self.height = height
        self.weight = weight
        self.BMI_baseline = BMI
        self.veg_int = veg_int
        self.fruit_int = fruit_int
        self.vol_int = vol_int
        self.alpha = 0.1

        # ---- Ratio parameter beta = lambda^S / lambda^F, with lambda^F fixed to 1 ----
        self.beta = self.model.beta

        # ---- Social signalling base rates ----
        # qH: normalised mean of healthy-eating intentions (veg, fruit, wholegrain; scale 1–7)
        raw_intent = (self.veg_int + self.fruit_int + self.vol_int) / 3
        self.qH_social = np.clip((raw_intent - 1) / 6, 0.01, 0.99)
        # qT: taste signalling is near-universal; fixed global parameter
        self.qT_social = self.model.social_qT_mean

        # ---- Food environment counts ----
        self.food_H_counts = {"Healthy": 0, "Unhealthy": 0}
        self.food_T_counts = {"Tasty": 0, "NotTasty": 0}
        self.joint_counts = {"HT": 0, "HN": 0, "UT": 0, "UN": 0}

        # ---- Social interaction counts ----
        self.social_H_count = 0
        self.social_T_count = 0
        self.social_K = 0  # number of social interactions seen

    def move(self):
        """Move agent to the next cell in the row."""
        x, y = self.pos
        new_x = (x + 1) % self.model.grid.width
        self.model.grid.move_agent(self, (new_x, y))

    def observe(self):
        """
        One time step:
        1) Observe current food patch and update food counts.
        2) Draw one social interaction and update social counts.
        3) Compute P_F and P_S (products of marginal skews).
        4) phi = P_F + beta * P_S.
        5) Exponential smoothing update of belief with alpha.
        """
        # ----- (1) FOOD: observe patch and update counts -----
        cell_contents = self.model.grid.get_cell_list_contents([self.pos])
        self.ptype = next(
            (content.type for content in cell_contents if isinstance(content, Patch)),
            None,
        )

        if self.ptype is not None:
            self.food_observed.append(self.ptype)
            self._update_food_counts(self.ptype)

        # ----- (2) SOCIAL: draw simple coin flips for H_t and T_t -----
        self._update_social_signals()

        # ----- (3) Compute pseudocontingency products -----
        P_F = self._compute_food_pc()  # (p_H^F - 0.5) * (p_T^F - 0.5)
        P_S = self._compute_social_pc()  # (p_H^S - 0.5) * (p_T^S - 0.5)

        # ----- (4) Aggregate effect (add 0.5, because empirical health-taste beliefs are [0,1]) -----
        phi = 0.5 + P_F + self.beta * P_S

        # ----- (5) Exponential smoothing of belief -----
        self.ht_belief = (1.0 - self.alpha) * self.ht_belief + self.alpha * phi
        self.ht_belief = np.clip(self.ht_belief, 0, 1)

    # ---------- Helpers: Food environment ----------
    def _update_food_counts(self, food_type: str):
        """Update marginal and joint frequency counts for food environment."""
        self.joint_counts[food_type] += 1

        # First letter: H vs U
        if food_type[0] == "H":
            self.food_H_counts["Healthy"] += 1
        else:
            self.food_H_counts["Unhealthy"] += 1

        # Second letter: T vs N
        if food_type[1] == "T":
            self.food_T_counts["Tasty"] += 1
        else:
            self.food_T_counts["NotTasty"] += 1

    def _compute_food_pc(self) -> float:
        """
        P_F = (p_H^F - 0.5)*(p_T^F - 0.5)
        where p_H^F and p_T^F are marginals from observed food counts.
        Returns 0.0 if no observations yet (neutral).
        """
        total_obs = sum(self.joint_counts.values())
        if total_obs == 0:
            return 0.0

        pH = self.food_H_counts["Healthy"] / total_obs
        pT = self.food_T_counts["Tasty"] / total_obs
        dH = pH - 0.5
        dT = pT - 0.5
        return dH * dT

    # ---------- Helpers: Social environment ----------
    def _update_social_signals(self):
        """
        Draw one social interaction from a randomly chosen neighbor.
        If no neighbors, skip (no social update this step).
        """
        if not self.neighbors:
            return  # isolated: no social exposure
        
        j = self.random.choice(self.neighbors)

        # Use neighbor j's own base rates
        h = 1 if self.random.random() < j.qH_social else 0
        t = 1 if self.random.random() < j.qT_social else 0

        self.social_H_count += h
        self.social_T_count += t
        self.social_K += 1

    def _compute_social_pc(self) -> float:
        """
        P_S = (p_H^S - 0.5)*(p_T^S - 0.5)
        with p_H^S = social_H_count / K, p_T^S = social_T_count / K.
        Returns 0.0 if no social interactions yet (neutral).
        """
        if self.social_K == 0:
            return 0.0

        pH = self.social_H_count / self.social_K
        pT = self.social_T_count / self.social_K
        dH = pH - 0.5
        dT = pT - 0.5
        return dH * dT

    # ---------- Helper: BMI update from belief change ----------
    def update_BMI_from_belief(self):
        """
        Update BMI based on change in health-taste belief relative to the initial state.
        Uses the mediator-to-BMI effect (I3 = -4.34) from the mediation analysis.
        """
        gamma = 4.34  # effect size from mediation analysis  

        # Compute deviation from baseline belief
        delta_belief = self.ht_belief - self.ht_belief_baseline

        # Update BMI relative to baseline and clamp to zero to avoid negatives
        self.BMI = max(self.BMI_baseline - gamma * delta_belief, 0.0)

        # Update weight for consistency with the revised BMI
        self.weight = self.BMI * (self.height ** 2)

    def step(self):
        """Execute one step of the agent."""
        self.move()
        self.observe()
        self.update_BMI_from_belief()


class Patch(Agent):
    """A patch representing a type of food in the environment."""

    COLORS = {
        "HT": "green",  # Healthy and Tasty
        "HN": "blue",  # Healthy and Not Tasty
        "UT": "red",  # Unhealthy and Tasty
        "UN": "purple",  # Unhealthy and Not Tasty
    }

    def __init__(self, unique_id, model, patch_type):
        super().__init__(unique_id, model)
        self.type = patch_type

    def get_color(self):
        return self.COLORS.get(self.type, "white")
