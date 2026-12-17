"""création du réseau de neurones"""
import numpy as np

#fonction sigmoid
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

#poids du réseau de neurones
def init_weights(n_inputs, n_hidden, n_output, seed=1, use_biais=False):
    np.random.seed(seed)
    if use_biais:
        wH = np.random.uniform(-1, 1, (n_inputs + 1, n_hidden)) #la dernière ligne = les biais des neurones cachés
        wO = np.random.uniform(-1, 1, (n_hidden + 1, n_output)) #la derniere ligne = le biais du neurone de sortie
    else: 
        wH = np.random.uniform(-1, 1, (n_inputs, n_hidden)) #poids des entrées vers la couche cachée
        wO = np.random.uniform(-1, 1, (n_hidden, n_output)) #poids de la couche cachée vers la sortie
    return wH, wO

#on donne les entrées et les poids pour calculer la sortie du réseau de neurones
def feed_forward(X, wH, wO):
    #on regarde si le réseau a des biais : wH a alors uen ligne de plus que le nombre d'entrées
    avec_biais = (wH.shape[0] == len(X) + 1)
    if avec_biais:
        X = np.append(X, 1) # on ajoute l'entrée fixe 1 pour le biais

    netH = np.dot(X, wH) #calcul de la somme pondérée des entrées pour la couche cachée
    outH = sigmoid(netH) #application de la fonction sigmoid pour obtenir la sortie de la couche cachée

    if avec_biais:
        netO = np.dot(np.append(outH, 1), wO) #pareil : on ajoute l'entrée fixe 1 pour le biais de la sortie
    else:
        netO = np.dot(outH, wO) #calcul de la somme pondérée des sorties de la couche cachée pour la sortie
    outO = sigmoid(netO) #application de la fonction sigmoid pour obtenir la sortie finale
    return outH, outO

#backpropagation : on corrige les poids pour réduire l'erreur sur UN exemple
def backprop(x, cible, wH, wO, eta):
    avec_biais = (wH.shape[0] == len(x) + 1)
    #1 on fait un feedforward pour avoiroutH et outO 
    outH, outO = feed_forward(x, wH, wO)

    #2 delta de la sortie : différence entre la sortie et la cible
    deltaO = []
    for k in range(len(outO)):
        d = outO[k]*(1-outO[k])*(cible[k]-outO[k])
        deltaO.append(d)

    #3 delta de la couche cachée : on calcule l'erreur de la couche cachée
# on calcul avant de changer wO avec les anciens poids
    deltaH = []
    for j in range(len(outH)):
        somme = 0
        for k in range(len(outO)):
            somme = somme + deltaO[k]*wO[j][k]
        d = outH[j]*(1-outH[j])*somme
        deltaH.append(d)

    #on ajoute le 1 du biais à la fin des entrées et des sorties cachées
    if avec_biais:
        x = np.append(x, 1)
        outH = np.append(outH, 1)
        
    #4 on corrige les poids de la couche cachée vers la sortie
    for p in range(len(outH)):
        for q in range(len(deltaO)):
            wO[p][q] = wO[p][q] + eta*deltaO[q]*outH[p]

    #5 on corrige les poids des entrées vers la couche cachée
    for p in range(len(x)):
        for q in range(len(deltaH)):
            wH[p][q] = wH[p][q] + eta*deltaH[q]*x[p]

    return wH, wO
