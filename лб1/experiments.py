from graphs import create_test_graphs
from main import MMASGraphColoring


def conduct_experiments():
    """Проведення серії експериментів з різними параметрами."""
    
    graphs = create_test_graphs()
    results = {}
    
    # Набори параметрів для тестування
    param_sets = [
        {'alpha': 0, 'beta': 2, 'rho': 0.5, 'name': 'Тільки евристика'},
        {'alpha': 1, 'beta': 0, 'rho': 0.5, 'name': 'Тільки феромон'},
        {'alpha': 1, 'beta': 2, 'rho': 0.1, 'name': 'Повільне випаровування'},
        {'alpha': 1, 'beta': 2, 'rho': 0.9, 'name': 'Швидке випаровування'},
        {'alpha': 2, 'beta': 1, 'rho': 0.5, 'name': 'Сильний феромон'},
        {'alpha': 1, 'beta': 3, 'rho': 0.5, 'name': 'Сильна евристика'},
        {'alpha': 1, 'beta': 2, 'rho': 0.5, 'name': 'Збалансовані'}
    ]
    
    for graph_name, graph in graphs.items():
        print(f"\n{'='*60}")
        print(f"ТЕСТУВАННЯ НА ГРАФІ: {graph_name}")
        print(f"{'='*60}")
        
        graph_results = []
        
        for params in param_sets:
            print(f"\nПараметри: {params['name']}")
            
            # Запуск алгоритму
            aco = MMASGraphColoring(
                graph=graph,
                num_colors=8,
                num_ants=20,
                evaporation_rate=params['rho'],
                alpha=params['alpha'],
                beta=params['beta'],
                tau_max=1.0,
                tau_min=0.001
            )
            
            best_solution, best_cost = aco.run(50)
            
            # Збереження результатів
            graph_results.append({
                'parameters': params['name'],
                'alpha': params['alpha'],
                'beta': params['beta'], 
                'rho': params['rho'],
                'best_cost': best_cost,
                'solution': best_solution
            })
            
            print(f"Результат: {best_cost} кольорів")
        
        results[graph_name] = graph_results
    
    return results

def analyze_results(results):
    """Аналіз та візуалізація результатів експериментів."""
    
    print("\n\n" + "="*80)
    print("АНАЛІЗ РЕЗУЛЬТАТІВ ЕКСПЕРИМЕНТІВ")
    print("="*80)
    
    for graph_name, graph_results in results.items():
        print(f"\n{graph_name}:")
        print("-" * 70)
        print(f"{'Параметри':<20} {'α':<4} {'β':<4} {'ρ':<6} {'Кольорів':<10} {'Ефективність':<12}")
        print("-" * 70)
        
        best_result = min(graph_results, key=lambda x: x['best_cost'])
        worst_result = max(graph_results, key=lambda x: x['best_cost'])
        
        for result in graph_results:
            efficiency = "Найкращий" if result == best_result else "Середній" if result != worst_result else "Найгірший"
            print(f"{result['parameters']:<20} {result['alpha']:<4} {result['beta']:<4} "
                  f"{result['rho']:<6} {result['best_cost']:<10} {efficiency:<12}")
        
        print(f"\nВисновки для {graph_name}:")
        print(f"Найкращі параметри: {best_result['parameters']} "
              f"({best_result['best_cost']} кольорів)")
        print(f"Найгірші параметри: {worst_result['parameters']} "
              f"({worst_result['best_cost']} кольорів)")

# Запуск експериментів
if __name__ == "__main__":
    # Проведення експериментів
    experimental_results = conduct_experiments()
    
    # Аналіз результатів
    analyze_results(experimental_results)
    
    # Демонстрація анімації на одному з графів
    print("\n\nДЕМОНСТРАЦІЯ АНІМАЦІЇ ПРОЦЕСУ")
    test_graphs = create_test_graphs()
    #demo_graph = test_graphs["Цикл C6"]
    #demo_graph = test_graphs["Модифікований дводольний"]
    #demo_graph = test_graphs["Повний граф K5"]
    demo_graph = test_graphs["Щільний граф"]
    
    aco_demo = MMASGraphColoring(
        graph=demo_graph,
        num_colors=4,
        num_ants=15,
        evaporation_rate=0.5,
        alpha=1,
        beta=2
    )
    
    best_solution, best_cost = aco_demo.run(30)
    
    # Показати анімацію процесу
    aco_demo.visualize_animation()
    
    # Показати фінальні результати
    aco_demo.plot_results()