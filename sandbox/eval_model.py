import math
import sys

def load_vectors(filename):
    print("Đang nạp file vector từ:", filename)
    vectors = {}
    
    with open(filename, 'r', encoding='utf-8', errors='ignore') as f:
        # Dòng đầu tiên chứa số lượng từ và số chiều (vd: 71291 100)
        first_line = f.readline().strip().split()
        vocab_size = int(first_line[0])
        vector_dim = int(first_line[1])
        print(f"Tổng số từ vựng: {vocab_size}, Số chiều vector: {vector_dim}")
        
        for line in f:
            parts = line.strip().split()
            if len(parts) < vector_dim + 1:
                continue
            word = parts[0]
            vec = [float(x) for x in parts[1:vector_dim + 1]]
            
            # Chuẩn hóa vector về độ dài bằng 1 (Unit length)
            norm = math.sqrt(sum(x * x for x in vec))
            if norm > 0:
                vec = [x / norm for x in vec]
            vectors[word] = vec

    print("Nạp vector hoàn tất!\n")
    return vectors

def most_similar(word, vectors, top_n=5):
    if word not in vectors:
        print(f"Từ '{word}' không có trong từ vựng.")
        print("-" * 35)
        return

    target_vec = vectors[word]
    scores = []

    # Tích vô hướng của 2 vector đã chuẩn hóa chính là Cosine Similarity
    for w, vec in vectors.items():
        if w == word:
            continue
        dot_product = sum(t * v for t, v in zip(target_vec, vec))
        scores.append((w, dot_product))

    # Sắp xếp các từ có điểm tương đồng từ cao xuống thấp
    scores.sort(key=lambda x: x[1], reverse=True)

    print(f"5 từ gần nghĩa nhất với '{word}':")
    for w, score in scores[:top_n]:
        print(f"  - {w}: {score:.4f}")
    print("-" * 35)

if __name__ == "__main__":
    vec_file = "vectors.txt"
    vecs = load_vectors(vec_file)

    print("=== TRA CỨU TỪ ĐỒNG NGHĨA WORD2VEC ===")
    print("Nhập 'exit', 'quit' hoặc nhấn Enter trống để thoát chương trình.\n")

    while True:
        try:
            # Nhận từ từ bàn phím và chuyển về viết thường
            word_input = input("Nhập từ cần tìm: ").strip().lower()
            
            # Kiểm tra điều kiện thoát
            if word_input in ['exit', 'quit', '']:
                print("Đã thoát chương trình.")
                break
                
            most_similar(word_input, vecs)
            
        except (KeyboardInterrupt, EOFError):
            print("\nĐã thoát chương trình.")
            break
