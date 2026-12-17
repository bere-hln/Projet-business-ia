# expérience bonus : réseau avec biais (même réglages que l'expérience 1, à 3000 epochs)
import matplotlib
matplotlib.use('Agg') # pour ne pas ouvrir de fenêtre graphique
import matplotlib.pyplot as plt

from data import load_data, split_data
from train import train, classification_error

MAX_EPOCHS = 3000

# on charge les données et on fait le même split que dans experiment.py
X, Y = load_data("dataset_xor.csv")
X_train, Y_train, X_test, Y_test = split_data(X, Y, 1)

# lance une configuration avec biais et renvoie ses résultats sous forme de liste
def run(n_hidden, eta, mu, seed, max_epochs=MAX_EPOCHS):
    wH, wO, bad_history = train(X_train, Y_train, X_test, Y_train, n_hidden=n_hidden, eta=eta, mu=mu, max_epochs=max_epochs, seed=seed, log_file="experiment_tmp.csv", save_weights=False, verbose=False, use_biais=True)
    epochs = len(bad_history)
    converge = bad_history[-1] == 0
    err_train = classification_error(X_train, Y_train, wH, wO)
    err_test = classification_error(X_test, Y_test, wH, wO)

    return [n_hidden, eta, mu, seed, epochs, converge, err_train, err_test]

#experience avec biais : nombre de neurones cachés (3 seed chacun)
print(" Experiment with bias : number of hidden neurons (eta = 0.2, mu = 0.2)")
resultats = []
for n_hidden in [4,6,8,12,16]:
    for seed in [1,2,3]:
        r = run(n_hidden, 0.2, 0.2, seed)
        resultats.append(r)
        print("hidden =", r[0], "seed =", r[3], "epochs =", r[4], "converge =", r[5], "train =", round(r[6], 1), "test =", round(r[7], 1), "%")

# on ecrit tous les résultats dans un fichier CSV
fichier = open("experiments_biais_results.csv", "w")
fichier.write("n_hidden,eta,mu,seed,epochs,converge,train_error,test_error\n")
for r in resultats:
    fichier.write(",".join([str(v) for v in r]) + "\n")
fichier.close()
print("Results written to experiments_biais_results.csv")

#résumé : moyenne par nombre de neurones cachés
print("Summary of results with bias:")
print("n_hidden converge  avg_epochs  avg_train  avg_test")
tailles = []
for r in resultats:
    if r[0] not in tailles:
        tailles.append(r[0])

moy_train =[]
moy_test =[]
for h in tailles:
    lignes = [r for r in resultats if r[0] == h]
    n = len(lignes)
    nb_conv = sum([1 for r in lignes if r[5]])
    avg_epochs = sum([r[4] for r in lignes]) / n
    avg_train = sum([r[6] for r in lignes]) / n
    avg_test = sum([r[7] for r in lignes]) / n
    print(str(h).ljust(8), (str(nb_conv) + "/" + str(n)).ljust(9), str(round(avg_epochs)).ljust(11), str(round(avg_train, 1)).ljust(10), round(avg_test, 1))
    moy_train.append(avg_train)
    moy_test.append(avg_test)

#graphique : erreur moyenne en fonction du nombre de neurones cachés, avec biais
plt.figure(figsize=(8, 4.5))
plt.plot(tailles, moy_train, color ="#2A6FDB", marker="o", linewidth=1.5, label="Train" )
plt.plot(tailles, moy_test, color ="#d9622b", marker="o", linewidth=1.5, label="Test" )
plt.xlabel("Number of hidden neurons")
plt.ylabel("Average classification error (%)")
plt.title("With bias : average classification error vs number of hidden neurons")
plt.ylim(0, 100)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("hidden_vs_error_biais.png", dpi=150)
plt.close()
print("Graph saved to hidden_vs_error_biais.png")