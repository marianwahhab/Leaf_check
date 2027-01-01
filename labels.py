"""Class names used everywhere, in the order of the model's output units."""

# PlantVillage folder -> (crop, condition)
CLASSES = [
    ("Pepper,_bell___Bacterial_spot", "Bell pepper", "Bacterial spot"),
    ("Pepper,_bell___healthy", "Bell pepper", "Healthy"),
    ("Potato___Early_blight", "Potato", "Early blight"),
    ("Potato___Late_blight", "Potato", "Late blight"),
    ("Potato___healthy", "Potato", "Healthy"),
    ("Tomato___Bacterial_spot", "Tomato", "Bacterial spot"),
    ("Tomato___Early_blight", "Tomato", "Early blight"),
    ("Tomato___Late_blight", "Tomato", "Late blight"),
    ("Tomato___Leaf_Mold", "Tomato", "Leaf mold"),
    ("Tomato___Septoria_leaf_spot", "Tomato", "Septoria leaf spot"),
    ("Tomato___Spider_mites Two-spotted_spider_mite", "Tomato", "Spider mites"),
    ("Tomato___Target_Spot", "Tomato", "Target spot"),
    ("Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato", "Yellow leaf curl virus"),
    ("Tomato___Tomato_mosaic_virus", "Tomato", "Mosaic virus"),
    ("Tomato___healthy", "Tomato", "Healthy"),
]
FOLDERS = [c[0] for c in CLASSES]
NAMES = [f"{crop}: {cond}" for _, crop, cond in CLASSES]

# PlantDoc folder -> index in CLASSES. PlantDoc has no healthy-potato or target-spot photos.
PLANTDOC = {
    "Bell_pepper leaf spot": 0, "Bell_pepper leaf": 1,
    "Potato leaf early blight": 2, "Potato leaf late blight": 3,
    "Tomato leaf bacterial spot": 5, "Tomato Early blight leaf": 6,
    "Tomato leaf late blight": 7, "Tomato mold leaf": 8,
    "Tomato Septoria leaf spot": 9, "Tomato two spotted spider mites leaf": 10,
    "Tomato leaf yellow virus": 12, "Tomato leaf mosaic virus": 13, "Tomato leaf": 14,
}

# One line per class: what a person should see on the leaf if the prediction is right.
SIGNS = [
    "Small dark, water-soaked spots that turn brown and may drop out.",
    "Even green surface with no spots or yellowing.",
    "Brown spots with concentric rings, usually on older leaves first.",
    "Large, irregular dark patches, often with a pale edge or white growth underneath.",
    "Even green surface with no spots or yellowing.",
    "Many small dark spots, often with yellowing around them.",
    "Brown spots with target-like rings and a yellow halo.",
    "Large, greasy grey-green to brown patches that spread quickly.",
    "Pale yellow patches on top with olive-grey mold underneath.",
    "Many small round spots with grey centres and dark edges.",
    "Fine pale speckling, sometimes with thin webbing underneath.",
    "Brown spots with faint rings; easy to confuse with early blight.",
    "Small leaves that curl upward and turn yellow at the edges.",
    "Light and dark green mottling, sometimes with narrow, distorted leaves.",
    "Even green surface with no spots or yellowing.",
]
