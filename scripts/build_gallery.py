import os
import cv2
import numpy as np
from insightface.app import FaceAnalysis

DB_DIR = "/workspace/app/face_db"
OUT_DIR = "/workspace/app/face_gallery"
OUT_TXT = os.path.join(OUT_DIR, "gallery.txt")

EMB_DIM = 512


def l2_normalize(vec):
    vec = vec.astype(np.float32)
    norm = np.linalg.norm(vec)
    if norm < 1e-12:
        return vec
    return vec / norm


def safe_name(name):
    return name.strip().replace(" ", "_")


def write_gallery_txt(path, names, embeddings):
    with open(path, "w", encoding="utf-8") as f:
        for name, emb in zip(names, embeddings):
            emb = l2_normalize(emb)

            if emb.shape[0] != EMB_DIM:
                raise ValueError(
                    f"Embedding dim of {name} is {emb.shape[0]}, expected {EMB_DIM}"
                )

            emb_str = " ".join(f"{float(x):.9f}" for x in emb)
            f.write(f"{name} {emb_str}\n")


def main():
    if not os.path.exists(DB_DIR):
        raise FileNotFoundError(f"DB_DIR not found: {DB_DIR}")

    os.makedirs(OUT_DIR, exist_ok=True)

    print("[INFO] Loading InsightFace buffalo_l...")
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640))

    names = []
    embeddings = []

    for person_name in sorted(os.listdir(DB_DIR)):
        person_dir = os.path.join(DB_DIR, person_name)

        if not os.path.isdir(person_dir):
            continue

        person_id = safe_name(person_name)
        person_embeddings = []

        print("-----------------------------------")
        print(f"[PERSON] {person_name}")

        for file_name in sorted(os.listdir(person_dir)):
            if not file_name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            img_path = os.path.join(person_dir, file_name)
            img = cv2.imread(img_path)

            if img is None:
                print(f"[WARN] Cannot read image: {img_path}")
                continue

            faces = app.get(img)

            if len(faces) == 0:
                print(f"[WARN] No face found: {img_path}")
                continue

            face = max(
                faces,
                key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])
            )

            emb = face.normed_embedding.astype(np.float32)
            emb = l2_normalize(emb)

            if emb.shape[0] != EMB_DIM:
                print(f"[WARN] Invalid embedding dim {emb.shape[0]}: {img_path}")
                continue

            person_embeddings.append(emb)
            print(f"[OK] {person_id}: {file_name}")

        if len(person_embeddings) == 0:
            print(f"[SKIP] {person_id}: no valid face image")
            continue

        mean_emb = np.mean(person_embeddings, axis=0).astype(np.float32)
        mean_emb = l2_normalize(mean_emb)

        names.append(person_id)
        embeddings.append(mean_emb)

        print(f"[DONE] {person_id}: {len(person_embeddings)} images")

    if len(embeddings) == 0:
        print("[ERROR] No valid embeddings found.")
        return

    embeddings = np.stack(embeddings, axis=0).astype(np.float32)

    write_gallery_txt(OUT_TXT, names, embeddings)

    print("===================================")
    print(f"Saved gallery TXT to: {OUT_TXT}")
    print(f"People count: {len(names)}")
    print(f"People: {names}")
    print(f"Embedding dim: {embeddings.shape[1]}")
    print("===================================")


if __name__ == "__main__":
    main()
