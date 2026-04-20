import os
import gzip
import struct
import argparse
import urllib.request
from pathlib import Path
from PIL import Image, ImageOps
import numpy as np

MNIST_BASE_URL = "http://yann.lecun.com/exdb/mnist/"
MNIST_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}
MNIST_MIRRORS = [
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "http://yann.lecun.com/exdb/mnist/",
]

def is_valid_gzip(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            sig = f.read(2)
        return sig == b"\x1f\x8b"
    except OSError:
        return False

def download_mnist(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)

    for _, fname in MNIST_FILES.items():
        out_path = data_dir / fname

        if out_path.exists() and not is_valid_gzip(out_path):
            print(f"[WARN] {fname} exists but is not a valid .gz. Deleting...")
            try:
                out_path.unlink()
            except OSError:
                pass

        if out_path.exists():
            continue

        ok = False
        last_err = None

        for base in MNIST_MIRRORS:
            url = base + fname
            try:
                print(f"Downloading {fname} from {base} ...")
                urllib.request.urlretrieve(url, out_path)

                if not is_valid_gzip(out_path):
                    print(f"[WARN] Downloaded file is not gzip (probably HTML). Trying next mirror...")
                    try:
                        out_path.unlink()
                    except OSError:
                        pass
                    continue

                ok = True
                break

            except Exception as e:
                last_err = e
                if out_path.exists():
                    try:
                        out_path.unlink()
                    except OSError:
                        pass

        if not ok:
            raise RuntimeError(
                f"Failed to download valid gzip file: {fname}. Last error: {last_err}"
            )

    print("MNIST is ready.")

def read_idx_gz(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic = struct.unpack(">I", f.read(4))[0]
        if magic == 2049:  # labels
            n = struct.unpack(">I", f.read(4))[0]
            data = np.frombuffer(f.read(), dtype=np.uint8)
            if data.size != n:
                raise ValueError(f"Label count mismatch in {path}: expected {n}, got {data.size}")
            return data
        elif magic == 2051:  # images
            n, rows, cols = struct.unpack(">III", f.read(12))
            data = np.frombuffer(f.read(), dtype=np.uint8)
            expected = n * rows * cols
            if data.size != expected:
                raise ValueError(f"Image bytes mismatch in {path}: expected {expected}, got {data.size}")
            return data.reshape(n, rows, cols)
        else:
            raise ValueError(f"Unknown IDX magic number {magic} in {path}")


def load_mnist(data_dir: Path):
    x_train = read_idx_gz(data_dir / MNIST_FILES["train_images"])
    y_train = read_idx_gz(data_dir / MNIST_FILES["train_labels"])
    x_test = read_idx_gz(data_dir / MNIST_FILES["test_images"])
    y_test = read_idx_gz(data_dir / MNIST_FILES["test_labels"])
    return x_train, y_train, x_test, y_test


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -500, 500)
    return 1.0 / (1.0 + np.exp(-x))


class NeuralNetwork:
    def __init__(self, input_nodes: int, hidden_nodes: int, output_nodes: int, learning_rate: float):
        self.inodes = input_nodes
        self.hnodes = hidden_nodes
        self.onodes = output_nodes
        self.lr = learning_rate

        self.wih = np.random.normal(0.0, pow(self.inodes, -0.5), (self.hnodes, self.inodes))
        self.who = np.random.normal(0.0, pow(self.hnodes, -0.5), (self.onodes, self.hnodes))

    def train(self, inputs_list: np.ndarray, targets_list: np.ndarray) -> None:
        # column vectors
        inputs = np.array(inputs_list, ndmin=2).T
        targets = np.array(targets_list, ndmin=2).T

        hidden_inputs = self.wih @ inputs
        hidden_outputs = sigmoid(hidden_inputs)

        final_inputs = self.who @ hidden_outputs
        final_outputs = sigmoid(final_inputs)

        output_errors = targets - final_outputs
        hidden_errors = self.who.T @ output_errors

        self.who += self.lr * (output_errors * final_outputs * (1.0 - final_outputs)) @ hidden_outputs.T
        self.wih += self.lr * (hidden_errors * hidden_outputs * (1.0 - hidden_outputs)) @ inputs.T

    def query(self, inputs_list: np.ndarray) -> np.ndarray:
        inputs = np.array(inputs_list, ndmin=2).T
        hidden_outputs = sigmoid(self.wih @ inputs)
        final_outputs = sigmoid(self.who @ hidden_outputs)
        return final_outputs  # (10,1)
    def save(self, path: str) -> None:
        np.savez(path, wih=self.wih, who=self.who, lr=self.lr,
                 inodes=self.inodes, hnodes=self.hnodes, onodes=self.onodes)
    @staticmethod
    def load(path: str) -> "NeuralNetwork":
        data = np.load(path, allow_pickle=True)
        nn = NeuralNetwork(int(data["inodes"]), int(data["hnodes"]), int(data["onodes"]), float(data["lr"]))
        nn.wih = data["wih"]
        nn.who = data["who"]
        return nn

def scale_inputs(x_images: np.ndarray) -> np.ndarray:
    x = x_images.reshape(x_images.shape[0], -1).astype(np.float32)  # (N, 784)
    x = (x / 255.0) * 0.99 + 0.01
    return x

def preprocess_external_image(image_path: str) -> np.ndarray:
    img = Image.open(image_path)
    img = img.convert("L")

    img = ImageOps.fit(img, (28, 28), method=Image.Resampling.LANCZOS)

    arr = np.array(img).astype(np.float32)

    if arr.mean() > 127:
        arr = 255.0 - arr

    arr = (arr / 255.0) * 0.99 + 0.01

    return arr.reshape(-1)


def predict_image(nn: NeuralNetwork, image_path: str) -> int:
    x = preprocess_external_image(image_path)
    out = nn.query(x).reshape(-1)
    pred = int(np.argmax(out))
    print(f"\nPrediction for '{image_path}': {pred}")
    top3 = np.argsort(out)[-3:][::-1]
    print("Top-3 scores:")
    for k in top3:
        print(f"  {k}: {out[k]:.4f}")
    return pred


def one_hot_targets(labels: np.ndarray) -> np.ndarray:
    n = labels.shape[0]
    t = np.full((n, 10), 0.01, dtype=np.float32)
    t[np.arange(n), labels] = 0.99
    return t


def evaluate(nn: NeuralNetwork, x: np.ndarray, y: np.ndarray):
    correct = 0
    cm = np.zeros((10, 10), dtype=np.int32)  # [true, pred]

    for i in range(y.shape[0]):
        out = nn.query(x[i])
        pred = int(np.argmax(out))
        true = int(y[i])
        cm[true, pred] += 1
        if pred == true:
            correct += 1

    acc = correct / y.shape[0]
    return acc, cm


def main():
    parser = argparse.ArgumentParser(description="MNIST digit recognition (Rashid-style simple NN)")
    parser.add_argument("--data_dir", type=str, default="mnist_data")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--hidden", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--train", action="store_true", help="Train model and save it")
    parser.add_argument("--predict", nargs="+", default=None, help="Path(s) to image(s) to recognize")
    args = parser.parse_args()

    np.random.seed(args.seed)

    data_dir = Path(args.data_dir)
    model_path = data_dir / "mnist_nn_rashid.npz"

    if args.predict is not None:
        if not model_path.exists():
            print(f"Model not found: {model_path}")
            print("First train and save the model:")
            print("  python main.py --train")
            return

        print(f"Loading model from {model_path} ...")
        nn = NeuralNetwork.load(str(model_path))

        for image_path in args.predict:
            predict_image(nn, image_path)  # <- без debug

        return

    if args.train:
        download_mnist(data_dir)

        x_train_img, y_train, x_test_img, y_test = load_mnist(data_dir)

        x_train = scale_inputs(x_train_img)
        x_test = scale_inputs(x_test_img)
        t_train = one_hot_targets(y_train)

        nn = NeuralNetwork(input_nodes=784, hidden_nodes=args.hidden, output_nodes=10, learning_rate=args.lr)

        print(f"Training: epochs={args.epochs}, hidden={args.hidden}, lr={args.lr}")
        for e in range(1, args.epochs + 1):
            idx = np.random.permutation(x_train.shape[0])
            for i in idx:
                nn.train(x_train[i], t_train[i])

            acc, _ = evaluate(nn, x_test, y_test)
            print(f"Epoch {e}/{args.epochs} -> test accuracy: {acc:.4f}")

        final_acc, cm = evaluate(nn, x_test, y_test)
        print("\nFinal test accuracy:", f"{final_acc:.4f}")
        print("\nConfusion matrix (rows=true, cols=pred):\n", cm)

        nn.save(str(model_path))
        print(f"Model saved to {model_path}")
        return

    print("Choose a mode:")
    print("  Train and save model:  python main.py --train")
    print('  Predict image(s):      python main.py --predict "path.png"')

if __name__ == "__main__":
    main()