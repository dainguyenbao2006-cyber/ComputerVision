"""Wavelet Image Search Engine Application.

Provides indexing, vectorized top-K nearest-neighbor search by Hamming distance,
and an interactive Streamlit UI for visual image retrieval.
"""

from pathlib import Path
import sys
from typing import List, Optional, Tuple, Union
import numpy as np
from PIL import Image

from src.config import (
    DEFAULT_METHOD,
    HASH_SIDE,
    INDEX_PATH,
    LEVEL,
    RAW_DIR,
    WAVELET,
)
from src.dataset import load_image
from src.hashing import wavelet_hash


def build_index(
    image_dir: Union[str, Path] = RAW_DIR,
    out_path: Union[str, Path] = INDEX_PATH,
    wavelet: str = WAVELET,
    level: int = LEVEL,
    hash_side: int = HASH_SIDE,
    method: str = DEFAULT_METHOD,
) -> Tuple[List[str], np.ndarray]:
    """Scan directory, compute perceptual hashes, and save to a compressed .npz index."""
    image_dir = Path(image_dir)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".jfif"}
    image_files = sorted([p for p in image_dir.rglob("*") if p.suffix.lower() in valid_exts])

    if not image_files:
        raise ValueError(f"No valid images found in directory: {image_dir}")

    paths_list = []
    hashes_list = []

    print(f"Building index for {len(image_files)} images from: {image_dir}...")
    for p in image_files:
        try:
            img = load_image(p)
            h = wavelet_hash(img, wavelet=wavelet, level=level, hash_side=hash_side, method=method)
            paths_list.append(str(p.resolve()))
            hashes_list.append(h)
        except Exception as e:
            print(f"Skipping corrupt image {p}: {e}")

    hashes_matrix = np.array(hashes_list, dtype=bool)
    paths_arr = np.array(paths_list, dtype=object)

    np.savez_compressed(
        str(out_path),
        paths=paths_arr,
        hashes=hashes_matrix,
        wavelet=wavelet,
        level=level,
        hash_side=hash_side,
        method=method,
    )
    print(f"Successfully saved index to '{out_path}' (Matrix shape: {hashes_matrix.shape})")
    return paths_list, hashes_matrix


def load_index(index_path: Union[str, Path] = INDEX_PATH) -> Tuple[List[str], np.ndarray, dict]:
    """Load precomputed image index from a .npz file."""
    index_path = Path(index_path)
    if not index_path.exists():
        raise FileNotFoundError(f"Index file not found at: {index_path}")

    data = np.load(str(index_path), allow_pickle=True)
    paths = list(data["paths"])
    hashes = data["hashes"]
    metadata = {
        "wavelet": str(data["wavelet"]),
        "level": int(data["level"]),
        "hash_side": int(data["hash_side"]),
        "method": str(data["method"]),
    }
    return paths, hashes, metadata


def search(
    query_img: Union[str, Path, np.ndarray, Image.Image],
    hashes: np.ndarray,
    paths: List[str],
    top_k: int = 5,
    threshold: Optional[int] = None,
    wavelet: str = WAVELET,
    level: int = LEVEL,
    hash_side: int = HASH_SIDE,
    method: str = DEFAULT_METHOD,
) -> List[Tuple[str, int, float]]:
    """Vectorized nearest-neighbor search using Hamming distance.

    Args:
        query_img: Query image (filepath, numpy array, or PIL Image).
        hashes: 2D boolean array of database hashes of shape (N, n_bits).
        paths: List of database file paths corresponding to rows in `hashes`.
        top_k: Number of nearest matches to return.
        threshold: Optional maximum Hamming distance cutoff.

    Returns:
        List of tuples: (image_path, hamming_distance, similarity_score)
    """
    if isinstance(query_img, Image.Image):
        query_arr = np.array(query_img.convert("L"), dtype=np.float32)
    elif isinstance(query_img, (str, Path)):
        query_arr = load_image(query_img)
    else:
        query_arr = query_img.astype(np.float32)

    # Compute hash of query image
    q_hash = wavelet_hash(query_arr, wavelet=wavelet, level=level, hash_side=hash_side, method=method)

    # Vectorized bit-level XOR and sum across axis 1
    # np.count_nonzero(hashes != q_hash, axis=1) is highly optimized in C
    distances = np.count_nonzero(hashes != q_hash, axis=1)
    n_bits = hashes.shape[1]

    # Sort indices by ascending distance
    ranked_indices = np.argsort(distances)

    results = []
    for idx in ranked_indices:
        d = int(distances[idx])
        if threshold is not None and d > threshold:
            continue
        score = float(1.0 - (d / n_bits))
        results.append((paths[idx], d, score))
        if len(results) >= top_k:
            break

    return results


def run_streamlit_app():
    """Streamlit Web UI for interactive Wavelet Image Retrieval."""
    import streamlit as st

    st.set_page_config(
        page_title="Wavelet Image Similarity Search",
        page_icon="🔍",
        layout="wide",
    )

    st.title("🔍 Wavelet Perceptual Hash Image Search")
    st.markdown(
        "Upload a query image to retrieve similar or identical images from the dataset "
        "using 2D Discrete Wavelet Transform (DWT) perceptual hashing."
    )

    # Sidebar settings
    st.sidebar.header("⚙️ Search Configuration")
    top_k = st.sidebar.slider("Top-K results", min_value=1, max_value=10, value=5)
    max_thresh = st.sidebar.slider("Distance threshold (bits)", min_value=0, max_value=64, value=20)

    # Ensure index exists
    if not INDEX_PATH.exists():
        st.warning(f"Index file '{INDEX_PATH}' not found. Building now...")
        with st.spinner("Building index..."):
            build_index(RAW_DIR, INDEX_PATH)
        st.success("Index ready!")

    paths, hashes, meta = load_index(INDEX_PATH)
    st.sidebar.info(
        f"**Indexed images:** {len(paths)}\n\n"
        f"**Wavelet:** {meta['wavelet']}\n\n"
        f"**Level:** {meta['level']}\n\n"
        f"**Method:** {meta['method']}\n\n"
        f"**Hash size:** {hashes.shape[1]} bits"
    )

    if st.sidebar.button("🔄 Rebuild Database Index"):
        with st.spinner("Re-indexing images..."):
            paths, hashes, meta = build_index(RAW_DIR, INDEX_PATH)
        st.sidebar.success(f"Re-indexed {len(paths)} images!")

    # Query uploader
    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Query Image")
        uploaded_file = st.file_uploader("Upload an image (JPG, PNG, WEBP, JFIF)", type=["jpg", "jpeg", "png", "webp", "jfif"])

        if uploaded_file is not None:
            pil_query = Image.open(uploaded_file)
            st.image(pil_query, caption="Query Input", use_container_width=True)

            # Perform search
            results = search(
                pil_query,
                hashes,
                paths,
                top_k=top_k,
                threshold=max_thresh,
                wavelet=meta["wavelet"],
                level=meta["level"],
                hash_side=meta["hash_side"],
                method=meta["method"],
            )

    with col2:
        st.subheader("Top Matching Results")
        if uploaded_file is None:
            st.info("Please upload an image on the left to start searching.")
        elif not results:
            st.warning(f"No images found with Hamming distance <= {max_thresh} bits.")
        else:
            grid_cols = st.columns(min(len(results), 3))
            for i, (res_path, dist, score) in enumerate(results):
                with grid_cols[i % 3]:
                    res_img = Image.open(res_path)
                    st.image(res_img, use_container_width=True)
                    badge = "🟢 High Match" if dist <= 5 else ("🟡 Near Match" if dist <= 15 else "🔴 Weak Match")
                    st.markdown(
                        f"**Rank #{i+1}** - {badge}\n\n"
                        f"- **File:** `{Path(res_path).name}`\n"
                        f"- **Hamming Dist:** `{dist}` bits\n"
                        f"- **Similarity:** `{score * 100:.1f}%`"
                    )


if __name__ == "__main__":
    # Check if run with Streamlit or via CLI test
    if "streamlit" in sys.argv[0] or any("run" in arg for arg in sys.argv):
        run_streamlit_app()
    else:
        # CLI self-test mode
        print("Running CLI self-test for Image Search Engine...")
        idx_paths, idx_hashes = build_index(RAW_DIR, INDEX_PATH)
        loaded_paths, loaded_hashes, meta = load_index(INDEX_PATH)
        assert len(idx_paths) == len(loaded_paths), "Path count mismatch"
        assert idx_hashes.shape == loaded_hashes.shape, "Hash shape mismatch"
        print("Index persistence assert passed.")

        # Query test: search first image in dataset
        test_query = idx_paths[0]
        print(f"\nQuerying dataset with: {Path(test_query).name}")
        matches = search(test_query, loaded_hashes, loaded_paths, top_k=5)
        print("Top 5 results:")
        for rank, (p, d, s) in enumerate(matches, 1):
            print(f"  #{rank}: {Path(p).name:<25} | Distance: {d:<2} | Score: {s*100:.1f}%")

        assert matches[0][1] == 0, "Top-1 match for original query must have distance 0"
        print("Top-1 exact match verified.")

        # Query test with another image from the same semantic category
        from src.dataset import get_image_category
        cat = get_image_category(test_query)
        same_cat_cands = [p for p in loaded_paths if p != test_query and get_image_category(p) == cat]
        if same_cat_cands:
            cand_query = same_cat_cands[0]
            print(f"\nQuerying with same-category image ({cat}): {Path(cand_query).name}")
            cat_matches = search(cand_query, loaded_hashes, loaded_paths, top_k=5)
            for rank, (p, d, s) in enumerate(cat_matches, 1):
                c = get_image_category(p)
                print(f"  #{rank}: {Path(p).name:<35} | Category: {c:<15} | Dist: {d:<2} | Score: {s*100:.1f}%")
