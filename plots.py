# les graphiques, tracés à partir du fichier training_log.csv
import matplotlib
matplotlib.use('Agg') # pour ne pas ouvrir de fenêtre graphique
import matplotlib.pyplot as plt

# lit le fichier csv écrit par train.py et renvoie une liste par colonne
def read_csv(log_file="training_log.csv"):
    epochs = []
    bad_facts = []
    good_facts = []
    train_error = []
    test_error = []

    fichier = open(log_file, "r")
    lignes = fichier.readlines()
    fichier.close()

    for ligne in lignes[1:]:  # pour ignorer la première ligne avec les titres des colonnes
        morceaux = ligne.strip().split(",")
        epochs.append(int(morceaux[0]))
        bad_facts.append(int(morceaux[1]))
        good_facts.append(int(morceaux[2]))
        train_error.append(float(morceaux[3]))
        test_error.append(float(morceaux[4]))

    return epochs, bad_facts, good_facts, train_error, test_error

# graphique obligatoire : bad facts vs epoch
def plot_bad_facts(epochs, bad_facts, title ="bad_facts vs epoch", file_name="bad_facts_vs_epoch.png"):
    plt.figure(figsize=(8, 4.5))
    plt.plot(epochs, bad_facts,color="#2a6fdb", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Bad Facts")
    plt.title(title)
    plt.ylim(0, 27)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(file_name, dpi=150)
    plt.close()
    print("Graphique enregistré sous le nom :", file_name)



