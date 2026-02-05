import flwr as fl

strategy = fl.server.strategy.FedAvg(
    fraction_fit=0.5,        # Only some clients per round
    min_fit_clients=2,
    min_available_clients=2,
)

fl.server.start_server(
    server_address="0.0.0.0:8080",
    config=fl.server.ServerConfig(num_rounds=5),
    strategy=strategy,
)
