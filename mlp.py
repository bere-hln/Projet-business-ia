"""création du réseau de neurones"""
import numpy as np

#fonction sigmoid
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

#poids du réseau de neurones
def init_weights(n_inputs, n_hidden, n_output, seed=1):
    np.random.seed(seed)
    wH = np.random.uniform(-1, 1, (n_inputs, n_hidden)) #poids des entrées vers la couche cachée
    wO = np.random.uniform(-1, 1, (n_hidden, n_output)) #poids de la couche cachée vers la sortie
    return wH, wO

#on donne les entrées et les poids pour calculer la sortie du réseau de neurones
def feed_forward(X, wH, wO):
    netH = np.dot(X, wH) #calcul de la somme pondérée des entrées pour la couche cachée
    outH = sigmoid(netH) #application de la fonction sigmoid pour obtenir la sortie de la couche cachée

    netO = np.dot(outH, wO) #calcul de la somme pondérée des sorties de la couche cachée pour la sortie
    outO = sigmoid(netO) #application de la fonction sigmoid pour obtenir la sortie finale
    return outH, outO



if __name__ == "__main__":
    from data import load_data, split_data
 
    X, Y = load_data("dataset_xor.csv")
    X_train, Y_train, X_test, Y_test = split_data(X, Y)
 
    wH, wO = init_weights(5, 4, 1)
    print("wH :", wH.shape, " wO :", wO.shape)
 
    x = X_train[0]              # le premier exemple d'entraînement
    cible = Y_train[0]
    outH, outO = feed_forward(x, wH, wO)
    print("entrée      :", x)
    print("outH        :", outH.round(3))
    print("outO        :", outO.round(3))
    print("cible       :", cible)
    print("erreur      :", (cible - outO).round(3))