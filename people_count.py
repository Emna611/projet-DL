from ultralytics import YOLO
import cv2
import numpy as np
from collections import defaultdict
import os
import csv
import time

# Charger le modèle YOLO - essayer YOLOv8m en priorité
try:
    model = YOLO('yolov8m.pt')  # Modèle medium, plus précis
    print('✅ YOLOv8m chargé')
except:
    print('⚠️ YOLOv8m non disponible, tentative YOLOv11n...')
    try:
        model = YOLO('yolov11n.pt')
        print('✅ YOLOv11n chargé')
    except:
        print('❌ Erreur: aucun modèle disponible')
        exit(1)

# Dictionnaire des classes COCO pertinentes pour le travail sur PC et téléphone
PC_RELATED_OBJECTS = {
    'person': 0,
    'chair': 62,
    'laptop': 73,
    'monitor': 76,  # Écran/Moniteur
    'keyboard': 66,
    'mouse': 64,
    'desk': 60,
    'cell phone': 67,  # Téléphone en jaune
}

# Suivi des personnes près de postes de travail
person_workspace_map = defaultdict(lambda: {
    'detected_frames': 0,
    'pc_objects_nearby': [],
    'working_confidence': 0.0
})

def get_object_name(class_id):
    """Retourne le nom de l'objet basé sur l'ID de classe"""
    reverse_map = {v: k for k, v in PC_RELATED_OBJECTS.items()}
    return reverse_map.get(int(class_id), f"Unknown ({int(class_id)})")

def check_person_at_workspace(person_box, boxes, classes, frame_width, proximity_threshold=100):
    """
    Détecte si une personne travaille sur PC ou utilise un téléphone
    Args:
        person_box: coordonnées [x1, y1, x2, y2] de la personne
        boxes: toutes les boîtes détectées
        classes: classes de toutes les détections
        frame_width: largeur du frame
        proximity_threshold: distance en pixels pour considérer un objet comme "à proximité"
    """
    person_x1, person_y1, person_x2, person_y2 = map(int, person_box)
    person_cx = (person_x1 + person_x2) // 2
    person_cy = (person_y1 + person_y2) // 2
    
    nearby_objects = []
    pc_confidence = 0.0
    using_phone = False
    phone_confidence = 0.0
    
    for box, cls in zip(boxes, classes):
        class_id = int(cls)
        obj_name = get_object_name(class_id)
        
        obj_x1, obj_y1, obj_x2, obj_y2 = map(int, box)
        obj_cx = (obj_x1 + obj_x2) // 2
        obj_cy = (obj_y1 + obj_y2) // 2
        
        # Calculer la distance entre la personne et l'objet
        distance = np.sqrt((person_cx - obj_cx)**2 + (person_cy - obj_cy)**2)
        
        # Vérifier si c'est un téléphone (très proche de la personne)
        if class_id == 67:  # cell phone
            if distance < proximity_threshold * 0.8:  # Téléphone doit être plus proche
                using_phone = True
                phone_confidence = min(1.0, 1.0 - (distance / (proximity_threshold * 0.8)))
                nearby_objects.append("TELEPHONE")
        
        # Vérifier si c'est un objet pertinent pour le travail sur PC
        elif class_id in [62, 73, 76, 66, 64, 60]:  # chair, laptop, monitor, keyboard, mouse, desk
            if distance < proximity_threshold:
                nearby_objects.append(obj_name)
                
                # Augmenter la confiance selon le type d'objet
                if class_id == 76:  # Moniteur (très fort indicateur)
                    pc_confidence += 0.6
                elif class_id == 73:  # Laptop
                    pc_confidence += 0.5
                elif class_id == 66:  # Clavier
                    pc_confidence += 0.4
                elif class_id == 64:  # Souris
                    pc_confidence += 0.3
                elif class_id == 62:  # Chaise
                    pc_confidence += 0.2
                elif class_id == 60:  # Bureau
                    pc_confidence += 0.15
    
    # Normaliser la confiance
    pc_confidence = min(pc_confidence, 1.0)
    
    return {
        'nearby_objects': nearby_objects,
        'at_workspace': len([obj for obj in nearby_objects if obj != "TELEPHONE"]) > 0,
        'pc_confidence': pc_confidence,
        'using_phone': using_phone,
        'phone_confidence': phone_confidence
    }

# Connexion au flux RTSP
cap = cv2.VideoCapture("D:\\Desktop\\ProjetDL\\entreprise.mp4")

if not cap.isOpened():
    print("❌ Erreur de connexion au flux.")
    exit()

W, H = None, None

# Journalisation des prédictions (validation)
LOG_PREDICTIONS = True
PREDICTIONS_CSV = 'predictions.csv'
csv_file = None
csv_writer = None
frame_idx = 0

if LOG_PREDICTIONS:
    file_exists = os.path.exists(PREDICTIONS_CSV)
    csv_file = open(PREDICTIONS_CSV, 'a', newline='', encoding='utf-8')
    csv_writer = csv.DictWriter(csv_file, fieldnames=['frame', 'time_s', 'total', 'working', 'phone', 'idle'])
    if not file_exists or os.path.getsize(PREDICTIONS_CSV) == 0:
        csv_writer.writeheader()

while True:
    # Ignorer quelques frames pour améliorer les performances
    for _ in range(5):
        cap.grab()
    ret, frame = cap.retrieve()
    if not ret:
        print("❌ Erreur de lecture du flux vidéo.")
        break
    
    # Fixer la largeur à 800 pixels pour une image plus grande
    fixed_width = 1280  # Taille augmentée pour une meilleure visibilité
    if W is None or H is None:
        ratio = fixed_width / frame.shape[1]
        H = int(frame.shape[0] * ratio)
        W = fixed_width
    frame = cv2.resize(frame, (W, H))
    (h, w) = frame.shape[:2]

    # Détection avec YOLOv8 avec seuil de confiance plus bas
    results = model(frame, conf=0.3)  # Seuil de confiance à 0.3 au lieu de 0.5
    boxes = results[0].boxes.xyxy.cpu().numpy()
    classes = results[0].boxes.cls.cpu().numpy()
    confidences = results[0].boxes.conf.cpu().numpy()

    count_left = 0
    count_right = 0
    count_working = 0
    count_idle = 0
    count_on_phone = 0
    total_detected = 0

    # Traiter chaque détection
    for idx, (box, cls, conf) in enumerate(zip(boxes, classes, confidences)):
        if int(cls) == 0:  # Personne (classe 0 dans COCO)
            total_detected += 1
            x1, y1, x2, y2 = map(int, box)
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            
            # Vérifier si la personne travaille sur PC ou utilise un téléphone
            workspace_info = check_person_at_workspace(
                box, boxes, classes, w, 
                proximity_threshold=150
            )
            
            is_working = workspace_info['at_workspace']
            pc_confidence = workspace_info['pc_confidence']
            using_phone = workspace_info['using_phone']
            phone_confidence = workspace_info['phone_confidence']
            nearby_objects = workspace_info['nearby_objects']
            
            # Déterminer le statut et la couleur
            if using_phone:
                count_on_phone += 1
                status_text = "TELEPHONE"
                color = (0, 255, 255)  # Jaune pour téléphone
            elif is_working:
                count_working += 1
                status_text = "TRAVAILLE"
                color = (0, 255, 0)  # Vert pour travail
            else:
                count_idle += 1
                status_text = "INACTIF"
                color = (0, 0, 255)  # Rouge pour inactif
            
            # Couleur basée sur la confiance pour le travail sur PC
            if is_working:
                # Vert plus ou moins intense selon la confiance
                color_intensity = int(100 + 155 * pc_confidence)
                color = (0, color_intensity, 0)
            elif using_phone:
                # Jaune plus ou moins intense selon la confiance du téléphone
                color_intensity = int(100 + 155 * phone_confidence)
                color = (0, color_intensity, color_intensity)
            
            # Dessiner le rectangle autour de la personne
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.circle(frame, (cx, cy), 4, (255, 255, 0), -1)  # Cyan
            
            # Afficher le statut et la confiance
            cv2.putText(frame, f"{status_text} ({conf:.2f})", (x1, y1-25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            if is_working:
                objects_str = ", ".join(nearby_objects[:2])  # Afficher max 2 objets
                cv2.putText(frame, f"PC: {objects_str}", (x1, y1-5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            elif using_phone:
                cv2.putText(frame, f"Au telephone ({phone_confidence:.0%})", (x1, y1-5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    # Afficher les compteurs
    cv2.putText(frame, f"Total personnes: {total_detected}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f"Qui travaillent: {count_working}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(frame, f"Au telephone: {count_on_phone}", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(frame, f"Inactifs: {count_idle}", (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.putText(frame, f"Seuil de confiance: 0.3", (10, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(frame, f"Resolution: {W}x{H}", (10, 170),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # Ecrire les prédictions pour validation
    if LOG_PREDICTIONS and csv_writer is not None:
        frame_idx += 1
        # timestamp en secondes si dispo, sinon basé sur le temps système
        pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
        time_s = (pos_msec / 1000.0) if pos_msec and pos_msec > 0 else time.time()
        csv_writer.writerow({
            'frame': frame_idx,
            'time_s': f"{time_s:.3f}",
            'total': int(total_detected),
            'working': int(count_working),
            'phone': int(count_on_phone),
            'idle': int(count_idle)
        })

    # Afficher l'image
    cv2.imshow("Person Counter (YOLOv8)", frame)
    
    # Quitter avec la touche ESC
    if cv2.waitKey(1) == 27:
        break

# Libérer les ressources
cap.release()
cv2.destroyAllWindows()
if csv_file:
    try:
        csv_file.close()
    except Exception:
        pass