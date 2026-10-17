# fichier principal qui lance tout
from data import load_data, split_data
from mlp import feed_forward
from train import train, classification_error
from plots import read_csv, plot_bad_facts, plot_errors

# paramètres d'entrainement
N_HIDDEN = 4
ETA = 0.2
MU = 0.2   
MAX_EPOCHS = 1000
SEED = 1

# 1 on charge les données et on les sépare en train et test
X, Y = load_data("dataset_xor.csv")
X_train, Y_train, X_test, Y_test = split_data(X, Y, SEED)
print("Données chargées : train =", len(X_train), "test =", len(X_test))

# 2 on entraine le reseau et on écrit le fichier training_log.csv
wH, wO, bad_history = train(X_train, Y_train, X_test, Y_test, n_hidden=N_HIDDEN, eta=ETA, mu=MU, max_epochs=MAX_EPOCHS, seed=SEED)
print("Epochs effectués :", len(bad_history))
print("Bad facts à la dernière epoch:", bad_history[-1])

# 3 on affiche l'erreur de classification finale
print("Erreur de classification (train) :", round(classification_error(X_train, Y_train, wH, wO),2),"%")
print("Erreur de classification (test) :", round(classification_error(X_test, Y_test, wH, wO),2),"%")

# 4 on passe les 6 exemples de test dans le reseau
print("\nDétails des exemples de test:")
for i in range(len(X_test)):
    outH, outO = feed_forward(X_test[i], wH, wO)
    if outO[0] >= 0.5:
        classe = 1
    else :
        classe = 0

    if classe == Y_test[i][0]:
        resultat = "OK"
    else:
        resultat = "ERREUR"

    print("entrée", X_test[i].astype(int), "cible", int(Y_test[i][0]), "sortie", round(outO[0], 3), "classe ", classe, resultat)

# On trace les graphiques
epochs, bad_facts, good_facts, train_error, test_error = read_csv()
titre = "Bad facts vs epoch ("+str(N_HIDDEN)+" neurones cachés, eta="+str(ETA)+", mu="+str(MU)+")"
plot_bad_facts(epochs, bad_facts, titre)
plot_errors(epochs, train_error, test_error)
