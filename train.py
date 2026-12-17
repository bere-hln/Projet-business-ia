"""boucle d'entrainement"""
import numpy as np
from mlp import init_weights, feed_forward, backprop

#calcul de l'erreur de classification
def classification_error(X, Y, wH, wO):
    nb_erreurs = 0
    for i in range(len(X)):
        outH, outO = feed_forward(X[i], wH, wO)
        if outO[0] >= 0.5:
            classe = 1
        else:
            classe = 0
        if classe != Y[i][0]:
            nb_erreurs = nb_erreurs + 1
    return 100* nb_erreurs / len(X)

#fonction d'entrainement du réseau et historique des bad facts
def train(X_train, Y_train, X_test, Y_test, n_hidden=4, eta=0.2, mu =0.2, max_epochs=1000, seed=1, log_file="training_log.csv", save_weights=True, verbose=True, use_biais=False):
    # on fixe la topologie et on initialise les poids
    wH, wO = init_weights(5, n_hidden, 1, seed, use_biais)

    bad_history = []

    # on ouvre le fichier et on ecrit la ligne des titres
    log=open(log_file, "w")
    log.write("epoch,bad_facts,good_facts,train_error,test_error\n")

    for epoch in range(1, max_epochs+1):
        good_facts = 0
        bad_facts = 0

        # on passe tous les exemples d'entrainement
        for i in range(len(X_train)):
            x   =    X_train[i]
            cible = Y_train[i]
            outH, outO = feed_forward(x, wH, wO)

            # bad fact si l'erreur dépasse le seuil mu sur au moins un neurone de sortie
            mauvais = False
            for k in range(len(outO)):
                if abs(cible[k]-outO[k]) > mu:
                    mauvais = True

            if mauvais:
                wH, wO = backprop(x, cible, wH, wO, eta) # on corrige les poids
                bad_facts = bad_facts + 1
            else:
                good_facts = good_facts + 1
        bad_history.append(bad_facts)

        # on mesure l'erreur de classification sur les données d'entrainement et de test
        train_error = classification_error(X_train, Y_train, wH, wO)
        test_error = classification_error(X_test, Y_test, wH, wO)

        # on ecrit une ligne dans le csv après chaque epoch
        log.write(str(epoch)+","+str(bad_facts)+","+str(good_facts)+","+str(round(train_error, 2))+","+str(round(test_error, 2))+"\n")

        # on s'arrete si une epoch complète n'a aucun bad fact
        if bad_facts == 0:
            if verbose:
                print("Convergence atteinte à l'epoch", epoch)
            break

    log.close()
    # on sauvegarde les poids
    if save_weights:
        np.save("weights_wH.npy", wH)
        np.save("weights_wO.npy", wO)
    return wH, wO, bad_history

#test 
if __name__ == "__main__":
    from data import load_data, split_data

    X, Y = load_data("dataset_xor.csv")
    X_train, Y_train, X_test, Y_test = split_data(X, Y)

    wH, wO, bad_history = train(X_train, Y_train, X_test, Y_test, n_hidden=8, max_epochs=3000)

    print("Epochs effectués :", len(bad_history))
    print("Bad facts à la dernière epoch :", bad_history[-1])
    print("Erreur train :", classification_error(X_train, Y_train, wH, wO), "%")
    print("Erreur test  :", classification_error(X_test, Y_test, wH, wO), "%")

