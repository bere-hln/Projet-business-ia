# les expériences : on lance plusieurs configurations et on compare les résultats
import matplotlib
matplotlib.use('Agg') # pour ne pas ouvrir de fenêtre graphique
import matplotlib.pyplot as plt

from data import load_data, split_data
from train import train, classification_error

MAX_EPOCHS = 3000

# on charge les données et on en fait un seul split pour toutes les expériences

X, Y = load_data("dataset_xor.csv")
X_train, Y_train, X_test, Y_test = split_data(X, Y, 1)

# lance une configuration et renvoie ses résultats sous forme de liste
def run(n_hidden, eta, mu, seed=1, max_epochs=MAX_EPOCHS, log_file="training_log.csv", save_weights=True, verbose=True):
    wH, wO, bad_history = train(X_train, Y_train, X_test, Y_test,
                                n_hidden=n_hidden,
                                eta=eta,
                                mu=mu,
                                max_epochs=max_epochs,
                                seed=seed,
                                log_file="experiment_tmp.csv",
                                save_weights=False,
                                verbose=False)
    epochs = len(bad_history)
    converge = bad_history[-1] == 0
    err_train = classification_error(X_train, Y_train, wH, wO)
    err_test = classification_error(X_test, Y_test, wH, wO)
    
    return [n_hidden, eta, mu, seed, epochs, converge, err_train, err_test]

# experience 1 : nb de neuronnes cachés (3 seeds chacun)

print(" Experiment 1 : number of hidden neurons (eta = 0.2, mu = 0.2)")
resultats = []
for n_hidden in [4, 6, 8, 12, 16]:
    for seed in [1, 2, 3]:
        r = run(n_hidden, 0.2, 0.2, seed)
        resultats.append(r)
        print ("hidden =", r[0], "seed =", r[3], "epochs =", r[4], "converge =", r[5], "train =", round(r[6], 1), "test =", round(r[7], 1), "%")

# experience 2 : learning rate (8 neuronnes cachés, 3 seeds chacun)
print(" Experiment 2 : learning rate (n_hidden = 8, mu = 0.2)")
for eta in [0.05, 0.1, 0.5]:
    for seed in [1, 2, 3]:
        r = run(8, eta, 0.2, seed)
        resultats.append(r)
        print ("eta =", r[1], "seed =", r[3], "epochs =", r[4], "converge =", r[5], "train =", round(r[6], 1), "test =", round(r[7], 1), "%")

# on écrit tous les résultats dans un fichier CSV
fichier = open("experiments_results_" + str(MAX_EPOCHS) + ".csv", "w")
fichier.write("n_hidden,eta,mu,seed,epochs,converge,train_error,test_error\n")
for r in resultats:
    fichier.write(",".join([str(v) for v in r]) + "\n")
fichier.close()
print("Results written to experiments_results_" + str(MAX_EPOCHS) + ".csv")

# résumé : moyenne par configuration
print("Summary of results by configuration:")
print("n_hidden eta    converge  avg_epochs  avg_train  avg_test")
configs = []
for r in resultats:
    c = (r[0], r[1])  # configuration
    if c not in configs:
        configs.append(c)

moy_hidden = []
moy_test = []
moy_train = []
for c in configs:
    lignes = [r for r in resultats if (r[0], r[1]) == c]
    n = len(lignes)
    nb_conv = sum([1 for r in lignes if r[5]])
    avg_epochs = sum([r[4] for r in lignes]) / n
    avg_train = sum([r[6] for r in lignes]) / n
    avg_test = sum([r[7] for r in lignes]) / n
    print(str(c[0]).ljust(8), str(c[1]).ljust(6), (str(nb_conv) + "/" + str(n)).ljust(9), str(round(avg_epochs)).ljust(11), str(round(avg_train, 1)).ljust(10), round(avg_test, 1))
    if c[1] == 0.2:
        moy_hidden.append(c[0])
        moy_test.append(avg_test)
        moy_train.append(avg_train)

# graphique : erreur moyenne en fonction du nombre de neurones cachés
plt.figure(figsize=(8, 4.5))
plt.plot(moy_hidden, moy_train, color="#2a6fdb", marker="o", linewidth=1.5,label="Train")
plt.plot(moy_hidden, moy_test, color="#d9622b", marker="s", linewidth=1.5,label="Test")
plt.xlabel("Number of hidden neurons")
plt.ylabel("Average classification error (%)")
plt.title("Average classification error vs number of hidden neurons")
plt.ylim(0, 100)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("hidden_vs_error_" + str(MAX_EPOCHS) +".png", dpi=150)
plt.close()
print("Graph saved to hidden_vs_error_" + str(MAX_EPOCHS) + ".png")