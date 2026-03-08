import os
import cv2
import pandas as pd

IMAGE_FOLDER = "/home/shakthe/dataset/images"   # change if needed
CSV_FILE = "classification.csv"

DESCRIPTION_MAP = {
    ord("1"): "Studying/Reading",
    ord("2"): "watching phone",
    ord("3"): "talking",
    ord("4"): "looking left",
    ord("5"): "looking right",
    ord("6"): "looking down",
    ord("7"): "smiling",
    ord("8"): "eyes closed"

}

df = pd.read_csv(CSV_FILE)
# FORCE string type
df["attention"] = df["attention"].astype("object")
df["description"] = df["description"].astype("object")

# Replace NaN with empty string
df["attention"] = df["attention"].fillna("")
df["description"] = df["description"].fillna("")

# Start from first unlabeled
current_index = 0
for i in range(len(df)):
    if pd.isna(df.loc[i, "attention"]) or df.loc[i, "attention"] == "":
        current_index = i
        break

while current_index < len(df):

    image_name = df.loc[current_index, "image_name"]
    image_path = os.path.join(IMAGE_FOLDER, image_name)

    if not os.path.exists(image_path):
        print("Missing:", image_path)
        current_index += 1
        continue

    img = cv2.imread(image_path)

    attention = df.loc[current_index, "attention"]
    description = df.loc[current_index, "description"]

    display_text = f"{image_name} | {current_index+1}/{len(df)} | Att:{attention} | Desc:{description}"
    cv2.putText(img, display_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    cv2.imshow("Label Tool", img)
    key = cv2.waitKey(0)

    # -------- ATTENTION --------
    if key == ord("f"):
        df.at[current_index, "attention"] = "f"

    elif key == ord("d"):
        df.at[current_index, "attention"] = "d"

    # -------- DESCRIPTION --------
    elif key in DESCRIPTION_MAP:
        df.at[current_index, "description"] = DESCRIPTION_MAP[key]

    # -------- MANUAL NAVIGATION --------
    elif key == ord("b"):
        current_index = max(0, current_index - 1)
        continue

    elif key == ord("n"):
        current_index += 1
        continue

    # -------- SAVE --------
    elif key == ord("s"):
        df.to_csv(CSV_FILE, index=False)
        print("Saved")

    # -------- QUIT --------
    elif key == ord("q"):
        df.to_csv(CSV_FILE, index=False)
        print("Saved and Exiting")
        break

    # -------- AUTO MOVE ONLY IF BOTH FILLED --------
    attention = df.loc[current_index, "attention"]
    description = df.loc[current_index, "description"]

    if attention != "" and description != "":
        current_index += 1

cv2.destroyAllWindows()