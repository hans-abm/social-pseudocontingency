import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

from mesa import Model
from mesa.space import MultiGrid
from mesa.time import SimultaneousActivation
from mesa.datacollection import DataCollector
import networkx as nx
import random
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as cm
import pandas as pd
import numpy as np

# From agent.py import the agents
from agent import LearningAgent, Patch

class LearningModel(Model):
    """
    Main model of agents learning about health-taste relationships in foods.
    """
    def __init__(
        self,
        N=1046,
        width=100,
        height=1046,
        env_type='education',
        network_type='homophily',
        h_factor=10,
        seed=None,
        beta=1.0,
        social_qT_mean=0.8,
        diversity=0 
    ):
        
        super().__init__(seed=seed)
        self.num_agents = N
        self.grid = MultiGrid(width, height, True)
        self.schedule = SimultaneousActivation(self)
        self.env_type = env_type
        self.social_network = nx.Graph()
        self.network_type = network_type
        self.h_factor = h_factor
        self.robots = []  # List to store agents
        self.width = width
        self.current_step = 0
        self.diversity = diversity

        # --- initial health-taste beliefs for calibration ---
        #self.ht_belief = np.clip(np.random.normal(0.5, 0.15, size = N), 0, 1)

        # --- relative influence food environment versus social environment ---
        self.beta = beta

        # --- social signalling: taste is a fixed global rate; health derived per-agent from data ---
        self.social_qT_mean = social_qT_mean

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        # Build world
        self._create_agents()
        self._distribute_patches(self.env_type)
        self._create_social_network()

        # Data collection
        self.datacollector = DataCollector(
            agent_reporters={
                'id': 'unique_id',
                'ht': 'ht_belief',
                'ed': 'education',
                'BMI': 'BMI'
            }
        )

    # ------------------------- create agents -------------------------

    def _create_agents(self):
        """Create agents from the CSV data."""
        df = pd.read_csv('data/finaldf.csv')

        for i, row in df.iterrows():
            if i >= self.num_agents:
                break

            agent = LearningAgent(
                unique_id=i,
                model=self,
                row=i,
                ht_belief=row['ht'], #when calibrating: self.ht_belief[i],
                social_class=row['sc'],
                education=row['ed'],
                age=row['leeftijd'],
                sex=row['geslacht'],
                BMI=row['BMI'],
                height=row['height'],
                weight=row['weight'],
                veg_int=row['veg_int'],
                fruit_int=row['fruit_int'],
                vol_int=row['volkorn_int'],
            )

            self.grid.place_agent(agent, (0, i))
            self.schedule.add(agent)
            self.robots.append(agent)

    # ------------------------- create food environment -------------------------

    def _get_environment(self, env_type, education=None):
        """
        Get food type proportions based on environment type or education.
        """
        if env_type == 'education':
            if education == 1:
                # 80% unhealthy, 80% tasty (independent)
                return {'HT': 0.16, 'HN': 0.04, 'UT': 0.64, 'UN': 0.16}
            elif education == 2:
                # 78% unhealthy, 80% tasty (independent)
                return {'HT': 0.176, 'HN': 0.044, 'UT': 0.624, 'UN': 0.156}
            elif education == 3:
                # 76% unhealthy, 80% tasty (independent)
                return {'HT': 0.192, 'HN': 0.048, 'UT': 0.608, 'UN': 0.152}
            else:
                raise ValueError(f"Invalid education level: {education}")

        if env_type == 'balanced':
            return {'HT': 0.25, 'HN': 0.25, 'UT': 0.25, 'UN': 0.25}
        elif env_type == 'healthy':
            return {'HT': 0.75, 'HN': 0.05, 'UT': 0.15, 'UN': 0.05}
        elif env_type == 'unhealthy':
            return {'HT': 0.15, 'HN': 0.05, 'UT': 0.75, 'UN': 0.05}
        else:
            raise ValueError(f"Unknown env_type: {env_type}")

    def _distribute_patches(self, env_type):
        """Distribute patches across the grid based on environment type."""
        if env_type == 'education':
            for agent in self.robots:
                proportions = self._get_environment('education', agent.education)
                self._fill_row(agent.row, proportions)
        else:
            proportions = self._get_environment(env_type)
            for x in range(self.grid.width):
                self._fill_column(x, proportions)

    def _fill_row(self, y, proportions):
        patch_types = []
        for ptype, prop in proportions.items():
            num = int(self.grid.width * prop)
            patch_types.extend([ptype] * num)
        while len(patch_types) < self.grid.width:
            patch_types.append(random.choice(list(proportions.keys())))
        random.shuffle(patch_types)
        for x in range(self.grid.width):
            patch = Patch(f'patch_{x}_{y}', self, patch_types[x])
            self.grid.place_agent(patch, (x, y))

    def _fill_column(self, x, proportions):
        """Fill a column with patches based on given proportions."""
        patch_types = []
        for ptype, prop in proportions.items():
            num = int(self.grid.height * prop)
            patch_types.extend([ptype] * num)
        while len(patch_types) < self.grid.height:
            patch_types.append(random.choice(list(proportions.keys())))
        random.shuffle(patch_types)
        for y in range(self.grid.height):
            patch = Patch(f'patch_{x}_{y}', self, patch_types[y])
            self.grid.place_agent(patch, (x, y))


    # ------------------------- create social network -------------------------

    def _create_social_network(self):
        """Create the social network based on specified type."""
        creators = {
            'random': self._create_random_network,
            'small-world': self._create_small_world_network,
            'scale-free': self._create_scale_free_network,
            'homophily': self._create_homophily_network,
        }
        creator = creators.get(self.network_type)
        if not creator:
            raise ValueError(
                f"Unknown network type: {self.network_type}. "
                f"Please select random, small-world, scale-free, or homophily"
            )
        creator()

        # Assign neighbors to agents
        for agent in self.robots:
            agent.neighbors = [self.robots[n] for n in self.social_network.neighbors(agent.unique_id)]

    def _create_random_network(self):
        """Create random network."""
        self.social_network = nx.erdos_renyi_graph(self.num_agents, 0.1, seed=self.seed)

    def _create_small_world_network(self):
        """Create small-world network."""
        self.social_network = nx.watts_strogatz_graph(self.num_agents, 4, 0.1, seed=self.seed)

    def _create_scale_free_network(self):
        """Create scale-free network."""
        self.social_network = nx.barabasi_albert_graph(self.num_agents, 2, seed=self.seed)

    def _create_homophily_network(self):
        """Create homophily-based network based on education and degree."""
        initial_agents = 6
        self.social_network = nx.complete_graph(initial_agents)

        for new_id in range(initial_agents, self.num_agents):
            new_agent = self.robots[new_id]

            # Attachment probability combines degree and education similarity
            probs = []
            for existing_id in self.social_network.nodes():
                existing_agent = self.robots[existing_id]
                # The higher the h_factor, the more homophilous the network
                homophily = 1 / (1 + self.h_factor * abs(new_agent.education - existing_agent.education))
                degree = self.social_network.degree(existing_id)
                probs.append(degree * homophily)

            total = sum(probs)
            if total > 0:
                probs = [p / total for p in probs]
                # Select two connections (with replacement possible via random.choices)
                connections = random.choices(list(self.social_network.nodes()), weights=probs, k=2)
                for conn in connections:
                    self.social_network.add_edge(new_id, conn)


    # ------------------------- social network intervention -------------------------

    def _rewire_edges(self, fraction=0.1):
        """
        Rewire a fraction of edges randomly to increase diversity.
        Keeps number of edges constant but allows new cross-education links.
        """
        num_edges = self.social_network.number_of_edges()
        num_to_rewire = int(fraction * num_edges)

        edges = list(self.social_network.edges())
        random.shuffle(edges)

        for i in range(num_to_rewire):
            u, v = edges[i]
            # remove the edge
            self.social_network.remove_edge(u, v)

            # pick two random distinct nodes (ensure no self-loops or duplicates)
            new_u = random.choice(list(self.social_network.nodes()))
            new_v = random.choice(list(self.social_network.nodes()))
            while new_u == new_v or self.social_network.has_edge(new_u, new_v):
                new_u = random.choice(list(self.social_network.nodes()))
                new_v = random.choice(list(self.social_network.nodes()))

            self.social_network.add_edge(new_u, new_v)

        # update neighbors for agents
        for agent in self.robots:
            agent.neighbors = [self.robots[n] for n in self.social_network.neighbors(agent.unique_id)]


    # ------------------------- step & visuals -------------------------

    def step(self):
        """Execute one model step."""
        # Intervention: rewire edges
        if self.diversity > 0:
            self._rewire_edges(fraction=self.diversity)

        self.schedule.step()
        self.current_step += 1

        #self.datacollector.collect(self)
        # Collect data at the final step     
        if self.current_step == 200:
            self.datacollector.collect(self)

    def plot_network(self):
        """Visualize the social network."""
        plt.figure(figsize=(12, 12))
        pos = nx.spring_layout(self.social_network, scale=3.0, iterations=100, seed=self.seed)

        # Color nodes by education
        norm = mcolors.Normalize(vmin=1, vmax=3)
        cmap = cm.get_cmap('viridis')
        node_colors = [cmap(norm(agent.education)) for agent in self.robots]

        # Size nodes by belief (on [0,1])
        max_size = 500
        node_sizes = [max_size * agent.ht_belief for agent in self.robots]

        nx.draw_networkx(
            self.social_network,
            pos,
            node_color=node_colors,
            with_labels=True,
            node_size=node_sizes,
            font_size=8
        )
        plt.show()

    def plot_env(self):
        """Visualize the environment grid."""
        grid_matrix = []
        for y in range(self.grid.height):
            row = []
            for x in range(self.grid.width):
                cell_content = self.grid.get_cell_list_contents([(x, y)])
                patch = next((obj for obj in cell_content if isinstance(obj, Patch)), None)
                row.append(patch.get_color() if patch else "white")
            grid_matrix.append(row)

        fig, ax = plt.subplots(figsize=(10, 10))
        colors = ['red', 'blue', 'purple', 'green']
        cmap = mcolors.ListedColormap(colors)
        bounds = list(range(len(colors) + 1))
        norm = mcolors.BoundaryNorm(bounds, cmap.N)

        matrix = [[colors.index(color) if color in colors else -1 for color in row] for row in grid_matrix]
        ax.imshow(matrix, cmap=cmap, norm=norm)
        plt.show()

    # ------------------------- metrics -------------------------

    def calculate_network_metrics(self):
        """Calculate and return various network metrics."""
        G = self.social_network
        n_nodes = G.number_of_nodes()
        metrics = {
            'num_nodes': n_nodes,
            'num_links': G.number_of_edges(),
            'proportion': G.number_of_edges() / n_nodes if n_nodes > 0 else 0.0,
            'avg_degree': (sum(dict(G.degree()).values()) / n_nodes) if n_nodes > 0 else 0.0,
            'mean_path_length': nx.average_shortest_path_length(G) if nx.is_connected(G) else float('inf'),
            'global_clustering': nx.transitivity(G),
            'avg_local_clustering': nx.average_clustering(G),
        }
        return metrics

    def print_network_metrics(self):
        """Print network metrics in a formatted way."""
        metrics = self.calculate_network_metrics()
        print("\nNetwork Metrics Summary:")
        print("-----------------------")
        print(f"Number of Nodes: {metrics['num_nodes']}")
        print(f"Number of Links: {metrics['num_links']}")
        print(f"Proportion of links/nodes: {metrics['proportion']:.4f}")
        print(f"Average Degree: {metrics['avg_degree']:.2f}")
        print(f"Mean Path Length: {metrics['mean_path_length']:.2f}")
        print(f"Global Clustering Coefficient (transitivity): {metrics['global_clustering']:.4f}")
        print(f"Average Local Clustering Coefficient: {metrics['avg_local_clustering']:.4f}")
