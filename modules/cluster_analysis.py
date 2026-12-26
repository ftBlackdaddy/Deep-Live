from typing import Any

import numpy as np

# Faces at least this alike are one person. Measured with the recognition
# model on webcam recordings: one person scores 0.42 or more against
# themselves (0.75 typically), different people 0.21 at most.
SAME_PERSON = 0.4
# A face seen this often is a person, however often others are seen. Fewer
# can be a blurred or half hidden face that looks like nobody.
ENOUGH_FACES = 5


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-9)


def find_cluster_centroids(embeddings, max_k=10) -> Any:
    """Group a video's face embeddings into people. Returns one unit vector
    per person, the one seen most first, for up to ``max_k`` people."""
    if len(embeddings) == 0:
        raise ValueError("embeddings must not be empty")
    if max_k < 1:
        raise ValueError("max_k must be at least 1")

    faces = _unit(np.asarray(embeddings, dtype=np.float64))
    people = faces[:1].copy()  # the sum of each person's faces
    counts = np.ones(1, dtype=int)
    for face in faces[1:]:
        alike = _unit(people) @ face
        closest = int(np.argmax(alike))
        if alike[closest] >= SAME_PERSON:
            people[closest] += face
            counts[closest] += 1
        else:
            people = np.vstack([people, face])
            counts = np.append(counts, 1)

    enough = min(ENOUGH_FACES, counts.max() // 10)
    order = [i for i in np.argsort(-counts, kind="stable") if counts[i] >= enough]
    people = people[order[:50]]

    # Two poses of one person can have started a group each.
    while len(people) > 1:
        centers = _unit(people)
        alike = np.triu(centers @ centers.T, 1)
        first, second = np.unravel_index(np.argmax(alike), alike.shape)
        if alike[first, second] < SAME_PERSON:
            break
        people[first] += people[second]
        people = np.delete(people, second, axis=0)
    return _unit(people[:max_k])


def find_closest_centroid(centroids: list, normed_face_embedding) -> list:
    try:
        centroids = np.array(centroids)
        normed_face_embedding = np.array(normed_face_embedding)
        similarities = np.dot(centroids, normed_face_embedding)
        closest_centroid_index = np.argmax(similarities)
        
        return closest_centroid_index, centroids[closest_centroid_index]
    except ValueError:
        return None
