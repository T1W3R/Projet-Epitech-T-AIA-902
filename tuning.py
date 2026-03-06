from qlearning_taxi import q_learning_taxi

learning_rates = [0.01, 0.1, 0.2]
gammas = [0.9, 0.95, 0.99]
epsilon_decays = [0.99, 0.995, 0.999]

episodes = 5000

for lr in learning_rates:
    for g in gammas:
        for decay in epsilon_decays:

            print("\nTEST PARAMETRES")
            print("learning_rate =", lr)
            print("gamma =", g)
            print("epsilon_decay =", decay)

            q_learning_taxi(
                nb_episodes=episodes,
                learning_rate=lr,
                gamma=g,
                epsilon_decay=decay
            )

            