import numpy as np
import random
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.animation import FuncAnimation

class MMASGraphColoring:
    def __init__(self, graph, num_colors, num_ants, evaporation_rate=0.5, alpha=1, beta=2,
                 q=10, tau_max=1.0, tau_min=0.001):
        """
        Реалізація алгоритму MMAS для розфарбування графів.
        
        :param graph: Граф у форматі словника суміжності
        :param num_colors: Максимальна кількість кольорів
        :param num_ants: Кількість мурах у колонії
        :param evaporation_rate: Швидкість випаровування феромону
        :param alpha: Вплив феромону на вибір
        :param beta: Вплив евристики на вибір
        :param q: Константа для оновлення феромону
        :param tau_max: Максимальний рівень феромону
        :param tau_min: Мінімальний рівень феромону
        """
        self.graph = graph
        self.num_vertices = len(graph)
        self.num_colors = num_colors
        self.num_ants = num_ants
        self.rho = evaporation_rate
        self.alpha = alpha
        self.beta = beta
        self.q = q
        self.tau_max = tau_max
        self.tau_min = tau_min

        # Ініціалізація матриці феромону
        self.pheromone = np.full((self.num_vertices, self.num_colors), tau_max)
        
        # Історія для відстеження збіжності
        self.global_best_solution = None
        self.global_best_cost = float('inf')
        self.history = []
        self.solutions_history = []

    def run(self, max_iterations):
        """Основний метод запуску алгоритму."""
        for iteration in range(max_iterations):
            solutions = []
            
            # Кожна мураха будує рішення
            for _ in range(self.num_ants):
                solution, cost = self.construct_solution()
                solutions.append((solution, cost))
                
                # Оновлення глобального найкращого рішення
                if cost < self.global_best_cost:
                    self.global_best_solution = solution.copy()
                    self.global_best_cost = cost

            # Оновлення феромону
            best_solution, best_cost = min(solutions, key=lambda x: x[1])
            self.update_pheromone(best_solution, best_cost)

            # Збереження історії
            self.history.append(self.global_best_cost)
            self.solutions_history.append(self.global_best_solution.copy())
            
            print(f"Ітерація {iteration+1}: Найкращий результат = {self.global_best_cost}")

        return self.global_best_solution, self.global_best_cost

    def construct_solution(self):
        """Побудова рішення однією мурахою."""
        solution = [-1] * self.num_vertices
        colored = set()

        while len(colored) < self.num_vertices:
            # Вибір вершини за стратегією DSATUR
            vertex = self.select_vertex(solution, colored)
            # Вибір кольору з урахуванням феромону та евристики
            color = self.select_color(vertex, solution)
            solution[vertex] = color
            colored.add(vertex)

        cost = len(set(solution))
        return solution, cost

    def select_vertex(self, solution, colored):
        """Вибір вершини з найвищою насиченістю (DSATUR)."""
        uncolored = [v for v in range(self.num_vertices) if solution[v] == -1]
        
        max_saturation = -1
        candidate = None
        
        for v in uncolored:
            # Розрахунок насиченості (кількість різних кольорів сусідів)
            neighbor_colors = set()
            for neighbor in self.graph[v]:
                if solution[neighbor] != -1:
                    neighbor_colors.add(solution[neighbor])
            saturation = len(neighbor_colors)
            
            # Вибрати вершину з максимальною насиченістю
            if saturation > max_saturation or (
                saturation == max_saturation and 
                len(self.graph[v]) > len(self.graph.get(candidate, []))
            ):
                max_saturation = saturation
                candidate = v
                
        return candidate

    def select_color(self, vertex, solution):
        """Вибір кольору на основі ймовірнісного правила."""
        # Визначення допустимих кольорів (без конфліктів)
        feasible_colors = []
        for color in range(self.num_colors):
            conflict = False
            for neighbor in self.graph[vertex]:
                if solution[neighbor] == color:
                    conflict = True
                    break
            if not conflict:
                feasible_colors.append(color)
        
        # Якщо немає допустимих кольорів, вибрати випадковий
        if not feasible_colors:
            return random.randint(0, self.num_colors - 1)
        
        # Розрахунок ймовірностей вибору
        probabilities = []
        for color in feasible_colors:
            tau = self.pheromone[vertex, color]
            eta = 1.0  # Базова евристика
            score = (tau ** self.alpha) * (eta ** self.beta)
            probabilities.append(score)
        
        total = sum(probabilities)
        if total == 0:
            return random.choice(feasible_colors)
        
        # Нормалізація та вибір
        probabilities = [p / total for p in probabilities]
        return random.choices(feasible_colors, weights=probabilities, k=1)[0]

    def update_pheromone(self, solution, cost):
        """Оновлення феромону за правилами MMAS."""
        # Випаровування
        self.pheromone *= (1.0 - self.rho)
        
        # Додавання феромону найкращим рішенням
        delta_tau = self.q / cost
        for vertex, color in enumerate(solution):
            self.pheromone[vertex, color] += delta_tau
        
        # Обмеження рівнів феромону
        self.pheromone = np.clip(self.pheromone, self.tau_min, self.tau_max)

    def visualize_animation(self):
        """Створення анімації процесу розфарбування."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Підготовка графа
        G = nx.Graph()
        for node in self.graph:
            for neighbor in self.graph[node]:
                if node < neighbor:
                    G.add_edge(node, neighbor)
        
        pos = nx.spring_layout(G, seed=42)
        
        def update(frame):
            ax1.clear()
            ax2.clear()
            
            # Поточне рішення
            solution = self.solutions_history[frame]
            
            # Візуалізація графа
            node_colors = [solution[node] for node in G.nodes()]
            nx.draw(G, pos, ax=ax1, node_color=node_colors, 
                   cmap=plt.cm.Set3, node_size=500, with_labels=True,
                   font_weight='bold', edge_color='gray')
            ax1.set_title(f'Розфарбування (Ітерація {frame+1})\n'
                         f'Кольорів: {len(set(solution))}')
            
            # Графік збіжності
            ax2.plot(self.history[:frame+1], 'b-', linewidth=2)
            if frame < len(self.history):
                ax2.scatter(frame, self.history[frame], color='red', s=50)
            ax2.set_title('Графік збіжності')
            ax2.set_xlabel('Ітерація')
            ax2.set_ylabel('Кількість кольорів')
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
        
        anim = FuncAnimation(fig, update, frames=len(self.solutions_history), 
                           interval=800, repeat=False)
        plt.show()
        return anim

    def plot_results(self):
        """Комплексна візуалізація результатів."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Графік збіжності
        ax1.plot(self.history, 'b-', linewidth=2)
        ax1.set_title('Динаміка збіжності алгоритму')
        ax1.set_xlabel('Ітерація')
        ax1.set_ylabel('Кількість кольорів')
        ax1.grid(True, alpha=0.3)
        
        # 2. Фінальне розфарбування
        G = nx.Graph()
        for node in self.graph:
            for neighbor in self.graph[node]:
                if node < neighbor:
                    G.add_edge(node, neighbor)
        
        pos = nx.spring_layout(G, seed=42)
        node_colors = [self.global_best_solution[node] for node in G.nodes()]
        
        nx.draw(G, pos, ax=ax2, node_color=node_colors, 
               cmap=plt.cm.Set3, node_size=700, with_labels=True,
               font_weight='bold', font_size=10, edge_color='gray', width=2)
        ax2.set_title(f'Фінальне розфарбування\n'
                     f'Використано кольорів: {self.global_best_cost}')
        
        # 3. Матриця феромону
        im = ax3.imshow(self.pheromone, cmap='hot', aspect='auto')
        ax3.set_title('Матриця феромону')
        ax3.set_xlabel('Колір')
        ax3.set_ylabel('Вершина')
        plt.colorbar(im, ax=ax3)
        
        # 4. Порівняння ефективності
        iterations = list(range(1, len(self.history) + 1))
        ax4.bar(iterations, self.history, alpha=0.7, color='skyblue')
        ax4.set_title('Якість рішень по ітераціях')
        ax4.set_xlabel('Ітерація')
        ax4.set_ylabel('Кількість кольорів')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()