import os
import matplotlib.pyplot as plt

DATA_DIR = 'C:/Users/Castel/Desktop/Mode_CNN/Train'  # Chemin vers le dossier 'train'

#affiche nombre total d'images avant augmentation
class_counts = {class_name: len(os.listdir(os.path.join(DATA_DIR, class_name))) for class_name in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, class_name))}
total = sum(class_counts.values())
print("Nombre total d'images dans train avant augmentation :", total)
for class_name, count in class_counts.items():
    print(f"Classe {class_name}: {count} images")

class_counts = {}
for class_name in os.listdir(DATA_DIR):
    class_path = os.path.join(DATA_DIR, class_name)
    if os.path.isdir(class_path):
        class_counts[class_name] = len(os.listdir(class_path))

print("Répartition des images par classe dans train :")
for class_name, count in sorted(class_counts.items()):
    print(f"Classe {class_name}: {count} images")

plt.figure(figsize=(12, 6))
plt.bar(class_counts.keys(), class_counts.values())
plt.xticks(rotation=90)
plt.title("Répartition des images par classe dans train")
plt.xlabel("Classe")
plt.ylabel("Nombre d’images")
plt.tight_layout()
plt.show()