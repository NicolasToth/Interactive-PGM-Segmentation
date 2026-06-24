import tkinter as tk
from tkinter import ttk, filedialog, messagebox, Canvas, Button, Scale, HORIZONTAL

from PIL import Image, ImageTk
import numpy as np
import cv2
from skimage.segmentation import slic
from skimage.graph import rag_mean_color
from sklearn.mixture import GaussianMixture
import time


class PGM_Segmentation:
    def __init__(self, master):
        self.master = master
        self.master.title("PGM Segmentation")

        # --- DATA ---
        self.cv_image = None
        self.display_img = None
        self.obj_seeds = []
        self.bck_seeds = []
        self.current_mode = None
        self.current_mask = None
        self.photo = None

        # --- UI (Left Panel) ---
        self.button_frame = tk.Frame(master, width=220, bg='#2c3e50')
        self.button_frame.pack(fill=tk.Y, side=tk.LEFT)

        tk.Label(self.button_frame, text="PGM SETTINGS", fg='white', bg='#2c3e50', font=('Arial', 10, 'bold')).pack(
            pady=10)

        Button(self.button_frame, text="1. Load Image", command=self.load_image).pack(pady=5, padx=10, fill=tk.X)

        self.obj_btn = Button(self.button_frame, text="2. Mark Object", command=lambda: self.set_mode('object'),
                              bg='#e74c3c', fg='white')
        self.obj_btn.pack(pady=2, padx=10, fill=tk.X)

        self.bg_btn = Button(self.button_frame, text="3. Mark Background", command=lambda: self.set_mode('background'),
                             bg='#3498db', fg='white')
        self.bg_btn.pack(pady=2, padx=10, fill=tk.X)

        tk.Label(self.button_frame, text="Similarity Sigma:", fg='white', bg='#2c3e50').pack(pady=(10, 0))
        self.sigma_scale = Scale(self.button_frame, from_=5, to=100, orient=HORIZONTAL)
        self.sigma_scale.set(15)
        self.sigma_scale.pack(pady=5, padx=10, fill=tk.X)

        tk.Label(self.button_frame, text="Superpixel Density:", fg='white', bg='#2c3e50').pack(pady=(10, 0))
        self.sp_scale = Scale(self.button_frame, from_=100, to=1500, orient=HORIZONTAL)
        self.sp_scale.set(850)
        self.sp_scale.pack(pady=5, padx=10, fill=tk.X)

        self.segment_button = Button(self.button_frame, text="RUN PGM MATCHING", command=self.segment_image,
                                     state='disabled', bg='#2ecc71', font=('Arial', 10, 'bold'))
        self.segment_button.pack(pady=20, padx=10, fill=tk.X)

        self.eval_button = Button(self.button_frame, text="Evaluate Accuracy", command=self.evaluate_accuracy,
                                  state='disabled', bg='#f39c12')
        self.eval_button.pack(pady=5, padx=10, fill=tk.X)
        tk.Label(self.button_frame, text="Progress:", fg="white", bg='#2c3e50').pack(pady=(5, 0))
        self.progress = ttk.Progressbar(self.button_frame, orient=tk.HORIZONTAL, length=150, mode='determinate')
        self.progress.pack(pady=10, padx=10, fill=tk.X)

        # --- CANVAS ---
        self.canvas = Canvas(master, bg='#1a1a1a', highlightthickness=0)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    def load_image(self):
        path = filedialog.askopenfilename()
        if not path: return
        self.original_pil = Image.open(path).convert("RGB")
        self.cv_image = np.array(self.original_pil)
        self.display_img = self.original_pil.copy()
        self.display_img.thumbnail((800, 600))
        self.update_canvas(self.display_img)
        self.obj_seeds, self.bck_seeds = [], []
        self.segment_button['state'] = 'normal'

    def update_canvas(self, pil_img):
        self.photo = ImageTk.PhotoImage(pil_img)
        self.canvas.config(width=pil_img.width, height=pil_img.height)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor='nw')

    def set_mode(self, mode):
        if self.cv_image is None:
            messagebox.showwarning("Missing data", "You must first load image data!")
            return

        self.current_mode = mode
        self.canvas.bind("<Button-1>", self.add_seed)

    def add_seed(self, event):
        color = 'red' if self.current_mode == 'object' else 'blue'
        seed_list = self.obj_seeds if self.current_mode == 'object' else self.bck_seeds
        seed_list.append((event.x, event.y))
        self.canvas.create_oval(event.x - 3, event.y - 3, event.x + 3, event.y + 3, fill=color, outline='white',
                                tags="seed")

    def segment_image(self):
        if self.cv_image is None or not self.obj_seeds or not self.bck_seeds:
            messagebox.showwarning("Seeds missing", "Mark both Object and Background seeds!")
            return

        start_time = time.time()
        self.progress['value'] = 10
        self.master.update_idletasks()

        # 1. Superpixels
        n_sp = self.sp_scale.get()
        segments = slic(self.cv_image, n_segments=n_sp, compactness=10, start_label=0)
        num_nodes = np.max(segments) + 1

        # 2. Features (Lab color space is better for segmentation than RGB)
        lab_img = cv2.cvtColor(self.cv_image, cv2.COLOR_RGB2LAB)
        features = np.zeros((num_nodes, 3))
        for i in range(num_nodes):
            features[i] = np.mean(lab_img[segments == i], axis=0)

        self.progress['value'] = 30

        # 3. Initial Assignment (unary potentials) using GMM
        ratio_w, ratio_h = self.cv_image.shape[1] / self.display_img.width, self.cv_image.shape[
            0] / self.display_img.height

        def get_seed_labels(seeds):
            nodes = []
            for sx, sy in seeds:
                rx, ry = int(sx * ratio_w), int(sy * ratio_h)
                nodes.append(segments[min(ry, segments.shape[0] - 1), min(rx, segments.shape[1] - 1)])
            return list(set(nodes))

        obj_node_indices = get_seed_labels(self.obj_seeds)
        bg_node_indices = get_seed_labels(self.bck_seeds)

        # GMM for initial estimation
        obj_feats = features[obj_node_indices]
        bg_feats = features[bg_node_indices]

        gmm_fg = GaussianMixture(n_components=1).fit(obj_feats)
        gmm_bg = GaussianMixture(n_components=1).fit(bg_feats)

        # Probability p(x | foreground)
        probs_fg = np.exp(gmm_fg.score_samples(features))
        probs_bg = np.exp(gmm_bg.score_samples(features))

        # Initial Matching Vector x (Probability that a node belongs to the object)
        x = probs_fg / (probs_fg + probs_bg + 1e-8)

        # Seed fixation (Hard constraints according to PGM)
        for idx in obj_node_indices: x[idx] = 1.0
        for idx in bg_node_indices: x[idx] = 0.0

        self.progress['value'] = 50

        # 4. PGM Iterative Process (Graph Matching)
        # Create affinity matrix W
        sigma = self.sigma_scale.get()
        rag = rag_mean_color(self.cv_image, segments)

        # Building adjacency matrix with weights
        W = np.zeros((num_nodes, num_nodes))
        for u, v, d in rag.edges(data=True):
            diff = features[u] - features[v]
            dist = np.linalg.norm(diff)
            weight = np.exp(- (dist ** 2) / (2 * sigma ** 2))
            W[u, v] = weight
            W[v, u] = weight

        # Matrix normalization
        D_inv = np.zeros(num_nodes)
        row_sums = np.sum(W, axis=1)
        D_inv[row_sums > 0] = 1.0 / row_sums[row_sums > 0]
        W_norm = W * D_inv[:, np.newaxis]

        # Iterations according to PGM
        # x_{t+1} = M * x_t, where M is the affinity matrix
        alpha = 0.1  # "Restart" parameter to keep seeds fixed
        x_init = x.copy()

        for _ in range(20):
            x = (1 - alpha) * (W_norm @ x) + alpha * x_init

        self.progress['value'] = 90

        # 5. Result
        self.current_mask = x[segments] > 0.5

        mask_to_save = (self.current_mask * 255).astype(np.uint8)
        cv2.imwrite("segmentation_mask.png", mask_to_save)

        # Save extracted object (original colors on a black background)
        extracted = self.cv_image.copy()
        extracted[~self.current_mask] = 0  # Everything outside the mask will be black
        cv2.imwrite("extracted_object.png", cv2.cvtColor(extracted, cv2.COLOR_RGB2BGR))

        res_view = self.cv_image.copy()
        mask_overlay = np.zeros_like(res_view)
        mask_overlay[self.current_mask] = [255, 0, 0]
        cv2.addWeighted(mask_overlay, 0.4, res_view, 0.6, 0, res_view)

        cv2.imwrite("segmented_result.png", cv2.cvtColor(res_view, cv2.COLOR_RGB2BGR))

        res_pil = Image.fromarray(res_view)
        res_pil.thumbnail((800, 600))
        self.update_canvas(res_pil)

        self.progress['value'] = 100
        self.eval_button['state'] = 'normal'
        self.last_time = time.time() - start_time
        print(f"PGM finished in: {self.last_time:.2f}s")

    def evaluate_accuracy(self):
        if self.current_mask is None: return
        path = filedialog.askopenfilename(title="Select Ground Truth")
        if not path: return

        if hasattr(self, "last_time"):
            runtime = self.last_time
        else:
            runtime = 0.0

        gt = np.array(Image.open(path).convert('L'))
        pred = cv2.resize(self.current_mask.astype(np.uint8), (gt.shape[1], gt.shape[0]),
                          interpolation=cv2.INTER_NEAREST)

        # Oxford trimap fix (1=obj, 2=bg, 3=border)
        if np.max(gt) == 3:
            mask_valid = (gt != 3)
            y_true = (gt[mask_valid] == 1)
            y_pred = (pred[mask_valid] > 0)
        else:
            y_true = (gt > 127)
            y_pred = (pred > 0)

        # IoU calculation (Jaccard Index)
        intersection = np.logical_and(y_pred, y_true).sum()
        union = np.logical_or(y_pred, y_true).sum()
        iou = intersection / union if union > 0 else 0

        # Dice coefficient calculation (F1-score)
        # Formula: (2 * TP) / (2 * TP + FP + FN) or (2 * intersection) / (area_pred + area_true)
        area_sum = y_pred.sum() + y_true.sum()
        dice = (2 * intersection) / area_sum if area_sum > 0 else 0

        print("\n======================")
        print("EVALUATION RESULTS")
        print("======================")
        print(f"IoU  : {iou:.4f}")
        print(f"Dice : {dice:.4f}")
        print(f"Time : {runtime:.4f} s")
        print("======================\n")

        messagebox.showinfo("Result", f"IoU Score: {iou:.4f}\nDice Score: {dice:.4f}\nTime: {runtime:.4f}s")


if __name__ == "__main__":
    root = tk.Tk()
    app = PGM_Segmentation(root)
    root.mainloop()