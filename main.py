from logistic_regression import DataLoader, LogisticRegression, Visualizer


def main() -> None:
    #Config
    DATA_PATH     = "dataset.csv"
    LEARNING_RATE = 0.01
    ITERATIONS    = 10_000

    #Load data
    loader = DataLoader(DATA_PATH).load()
    X_train, y_train = loader.X, loader.y
    print(loader)

    viz = Visualizer()
    viz.plot_data(X_train, y_train, title="Training Data")

    #Train
    print("\nTraining logistic regression...")
    model = LogisticRegression(learning_rate=LEARNING_RATE, iterations=ITERATIONS)
    model.fit(X_train, y_train)
    print(model)

    #Evaluate
    accuracy = model.score(X_train, y_train) * 100
    print(f"\nTraining accuracy: {accuracy:.2f}%")

    #Visualise results
    viz.plot_cost_history(model.cost_history_)
    viz.plot_decision_boundary(X_train, y_train, model.weights_, model.bias_)


if __name__ == "__main__":
    main()