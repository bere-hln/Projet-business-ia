"""gestion des données"""
import random
import numpy as np

"""lire le fichier csv et renvoie les x (entrées) et les y (sorties)"""
def load_data(file_path):
    X = [] 
    Y = []

    fichier = open(file_path, "r", encoding="utf-8-sig")
    lignes = fichier.readlines()

    fichier.close()
    for ligne in lignes [1:]:  # pour ignorer la première ligne avec les titres des colonnes
        ligne = ligne.strip() # pour enlever les espaces 
        morceaux = ligne.split(";") # pour séparer les valeurs 

        nombres = []
        for m in morceaux:
            nombres.append(int(m)) # convertir les valeurs en entiers et les ajouter à la liste nombres
        X.append(nombres[0:5])  # on prend les 5 premières colonnes pour X
        Y.append([nombres[5]])   # on prend la 6ème colonne pour Y


    """la liste devient un tableau numpy"""
    X = np.array(X,dtype=float)
    Y = np.array(Y,dtype=float)

    return X, Y

def split_data(X, Y, seed= 1):
    """mélanger les données"""
    random.seed(seed)

    """on fait la liste des lignes"""
    numeros = list(range(len(X)))
    random.shuffle(numeros)

#on fait la liste des lignes
    n_train = 26

    X_train = []
    Y_train = []
    X_test = []
    Y_test = []

#on sépare les données en train et test
    for i in numeros[:n_train]:
     X_train.append(X[i])
     Y_train.append(Y[i])

    for i in numeros[n_train:]:
     X_test.append(X[i])
     Y_test.append(Y[i])
    return np.array(X_train), np.array(Y_train), np.array(X_test), np.array(Y_test)

if __name__ == "__main__":
    X, Y = load_data("dataset_xor.csv")
    print("X :", X.shape, " Y :", Y.shape)

    X_train, Y_train, X_test, Y_test = split_data(X, Y)
    print("Train :", X_train.shape, " Test :", X_test.shape)