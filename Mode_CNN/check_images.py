import os
import matplotlib.pyplot as plt

# Remplace par le chemin de ton dossier décompressé
DATA_DIR = 'C:/Users/Castel/Downloads/archive/plantvillage dataset/color'  # Exemple : chemin vers le dossier 'color'

# Compter les images par classe
class_counts = {}
for class_name in os.listdir(DATA_DIR):
    class_path = os.path.join(DATA_DIR, class_name)
    if os.path.isdir(class_path):
        class_counts[class_name] = len(os.listdir(class_path))

# Afficher le nombre d’images par classe
print("Répartition des images par classe :")
for class_name, count in sorted(class_counts.items()):
    print(f"Classe {class_name}: {count} images")

# Créer un graphique pour visualiser
plt.figure(figsize=(12, 6))
plt.bar(class_counts.keys(), class_counts.values())
plt.xticks(rotation=90)
plt.title("Répartition des images par classe")
plt.xlabel("Classe")
plt.ylabel("Nombre d’images")
plt.tight_layout()
plt.show()