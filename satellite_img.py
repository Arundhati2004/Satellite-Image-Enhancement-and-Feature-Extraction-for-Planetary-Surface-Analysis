import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog
from tkinter.scrolledtext import ScrolledText
import rasterio
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import cv2
from skimage import filters, feature, exposure
from scipy import fftpack
from datetime import datetime
import os

class SatelliteImageAnalyzer:
    def __init__(self, master):
        self.master = master
        self.master.title("Universal Satellite/Space Image Proceesor")
        self.image_data = None
        self.image_path = None
        self.image_origin = None
        self.processed_images = []

        self.setup_gui()

    def setup_gui(self):
        menu = tk.Menu(self.master)
        self.master.config(menu=menu)

        file_menu = tk.Menu(menu)
        menu.add_cascade(label="File", menu=file_menu)
        file_menu.add_command(label="Open Image", command=self.load_image)
        file_menu.add_command(label="Save Report", command=self.save_report)

        process_menu = tk.Menu(menu)
        menu.add_cascade(label="Process", menu=process_menu)
        process_menu.add_command(label="Histogram Equalization", command=self.histogram_equalization)
        process_menu.add_command(label="Sobel Edge Detection", command=self.sobel_edge_detection)
        process_menu.add_command(label="Fourier Transform", command=self.fourier_transform)
        process_menu.add_command(label="Wavelet Transform (DCT)", command=self.wavelet_transform)
        process_menu.add_command(label="Otsu Thresholding", command=self.otsu_thresholding)
        process_menu.add_command(label="Feature Extraction (Canny + ORB)", command=self.feature_extraction)
        process_menu.add_command(label="Image Smoothing", command=self.image_smoothing)
        process_menu.add_command(label="Image Sharpening", command=self.image_sharpening)
        process_menu.add_command(label="Detect Vegetation", command=self.detect_vegetation)
        process_menu.add_command(label="Detect Water Bodies", command=self.detect_water)
        process_menu.add_command(label="Detect Urban Areas", command=self.detect_urban)
        process_menu.add_command(label="Detect Circular Features", command=self.detect_circles)
        process_menu.add_command(label="Color Object Detection", command=self.highlight_objects_in_color)

        self.report_text = ScrolledText(self.master, height=10, width=150)
        self.report_text.pack(fill=tk.X, padx=5, pady=5)

        self.canvas_frame = tk.Frame(self.master)
        self.canvas_frame.pack(fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(self.canvas_frame)
        self.scroll_x = tk.Scrollbar(self.canvas_frame, orient=tk.HORIZONTAL, command=self.canvas.xview)
        self.canvas.configure(xscrollcommand=self.scroll_x.set)

        self.scroll_x.pack(side=tk.BOTTOM, fill=tk.X)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.image_frame = tk.Frame(self.canvas)
        self.canvas.create_window((0, 0), window=self.image_frame, anchor='nw')
        self.image_frame.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))

    def load_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("Images", "*.tif *.jpg *.png")])
        if not file_path:
            return

        self.image_origin = simpledialog.askstring("Input", "Specify image origin (Earth, Mars, Moon, Unknown):")
        if self.image_origin:
            self.image_origin = self.image_origin.strip().lower()

        self.image_path = file_path
        ext = os.path.splitext(file_path)[-1].lower()

        if ext == '.tif':
            with rasterio.open(file_path) as src:
                self.image_data = src.read(1)
        else:
            img = cv2.imread(file_path)
            if img is None:
                messagebox.showerror("Error", "Unable to load image.")
                return
            self.image_data = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        self.processed_images = [("Original", self.image_data)]
        self.update_display()
        self.report_text.delete("1.0", tk.END)
        self.report_text.insert(tk.END, f"Loaded image: {file_path}\nImage origin: {self.image_origin.capitalize()}\n")

    def check_earth_only(self, operation_name):
        if self.image_origin != 'earth':
            messagebox.showinfo("Unavailable", f"{operation_name} is only supported for Earth images.")
            return False
        return True

    def update_display(self):
        for widget in self.image_frame.winfo_children():
            widget.destroy()

        for i, (title, img) in enumerate(self.processed_images):
            fig, ax = plt.subplots(figsize=(4, 3))
            if img.ndim == 2:
                ax.imshow(img, cmap='gray')
            else:
                ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            ax.set_title(title)
            ax.axis('off')
            fig.tight_layout()

            canvas = FigureCanvasTkAgg(fig, master=self.image_frame)
            canvas.draw()
            canvas.get_tk_widget().grid(row=0, column=i, padx=5, pady=5)

    def histogram_equalization(self):
        if self.image_data is None:
            return
        equalized = exposure.equalize_hist(self.image_data)
        self.processed_images.append(("Histogram Equalized", equalized))
        self.update_display()
        self.report_text.insert(tk.END, "Applied histogram equalization.\n")

    def sobel_edge_detection(self):
        if self.image_data is None:
            return
        sobel = filters.sobel(self.image_data)
        self.processed_images.append(("Sobel Edge", sobel))
        self.update_display()
        self.report_text.insert(tk.END, "Applied Sobel edge detection.\n")

    def fourier_transform(self):
        if self.image_data is None:
            return
        f = fftpack.fft2(self.image_data)
        fshift = fftpack.fftshift(f)
        magnitude_spectrum = np.log(np.abs(fshift) + 1)
        self.processed_images.append(("Fourier Transform", magnitude_spectrum))
        self.update_display()
        self.report_text.insert(tk.END, "Applied Fourier transform.\n")

    def wavelet_transform(self):
        if self.image_data is None:
            return
        wavelet = fftpack.dct(self.image_data.astype(float))
        self.processed_images.append(("Wavelet Transform (DCT)", np.abs(wavelet)))
        self.update_display()
        self.report_text.insert(tk.END, "Applied Wavelet (DCT) transform.\n")

    def otsu_thresholding(self):
        if self.image_data is None:
            return
        threshold = filters.threshold_otsu(self.image_data)
        binary = self.image_data > threshold
        self.processed_images.append(("Otsu Threshold", binary))
        self.update_display()
        self.report_text.insert(tk.END, f"Applied Otsu thresholding with threshold = {threshold:.2f}.\n")

    def feature_extraction(self):
        if self.image_data is None:
            return
        img_uint8 = cv2.normalize(self.image_data, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        canny = cv2.Canny(img_uint8, 100, 200)
        orb = cv2.ORB_create()
        keypoints, descriptors = orb.detectAndCompute(img_uint8, None)
        output = cv2.drawKeypoints(img_uint8, keypoints, None, color=(0, 255, 0), flags=0)
        self.processed_images.append(("Feature Extraction", output))
        self.update_display()
        self.report_text.insert(tk.END, f"Extracted {len(keypoints)} features using ORB and Canny.\n")

    def image_smoothing(self):
        if self.image_data is None:
            return
        smoothed = cv2.GaussianBlur(self.image_data, (5, 5), 0)
        self.processed_images.append(("Image Smoothing", smoothed))
        self.update_display()
        self.report_text.insert(tk.END, "Applied Gaussian smoothing.\n")

    def image_sharpening(self):
        if self.image_data is None:
            return
        kernel = np.array([[0, -1, 0], [-1, 5,-1], [0, -1, 0]])
        sharpened = cv2.filter2D(self.image_data, -1, kernel)
        self.processed_images.append(("Image Sharpening", sharpened))
        self.update_display()
        self.report_text.insert(tk.END, "Applied image sharpening.\n")

    def detect_vegetation(self):
        if not self.check_earth_only("Vegetation Detection"):
            return
        ndvi = (self.image_data - np.min(self.image_data)) / (np.max(self.image_data) - np.min(self.image_data))
        vegetation = ndvi > 0.4
        percent = np.mean(vegetation) * 100
        self.processed_images.append(("Vegetation", vegetation))
        self.update_display()
        self.report_text.insert(tk.END, f"Vegetation: {percent:.2f}% of image area.\n")

    def detect_water(self):
        if not self.check_earth_only("Water Detection"):
            return
        water = self.image_data < np.percentile(self.image_data, 20)
        percent = np.mean(water) * 100
        self.processed_images.append(("Water Bodies", water))
        self.update_display()
        self.report_text.insert(tk.END, f"Water: {percent:.2f}% of image area.\n")

    def detect_urban(self):
        if not self.check_earth_only("Urban Area Detection"):
            return
        edges = feature.canny(self.image_data, sigma=2)
        density = cv2.blur(edges.astype(float), (15, 15))
        urban = density > 0.1
        percent = np.mean(urban) * 100
        self.processed_images.append(("Urban Areas", urban))
        self.update_display()
        self.report_text.insert(tk.END, f"Urban: {percent:.2f}% of image area.\n")

    def detect_circles(self):
        if self.image_data is None:
            return
        img = (255 * (self.image_data - np.min(self.image_data)) / (np.max(self.image_data) - np.min(self.image_data))).astype(np.uint8)
        img = cv2.medianBlur(img, 5)
        circles = cv2.HoughCircles(img, cv2.HOUGH_GRADIENT, dp=1.2, minDist=30, param1=50, param2=30, minRadius=5, maxRadius=50)
        output = np.stack([img]*3, axis=-1)
        count = 0
        if circles is not None:
            circles = np.uint16(np.around(circles))
            for i in circles[0, :]:
                cv2.circle(output, (i[0], i[1]), i[2], (0, 255, 0), 2)
            count = len(circles[0])
        self.processed_images.append(("Detected Circles", output))
        self.update_display()
        self.report_text.insert(tk.END, f"Circles detected: {count}\n")

    def highlight_objects_in_color(self):
        if not self.check_earth_only("Color Object Detection"):
            return
        norm_img = cv2.normalize(self.image_data, None, 0, 255, cv2.NORM_MINMAX)
        gray = norm_img.astype(np.uint8)
        h, w = gray.shape

        color_img = np.zeros((h, w, 3), dtype=np.uint8)

        veg_mask = gray > 180
        water_mask = gray < 50
        edges = cv2.Canny(gray, 100, 200)
        urban_mask = cv2.dilate(edges, None, iterations=2) > 0

        color_img[veg_mask] = [0, 255, 0]
        color_img[water_mask] = [255, 0, 0]
        color_img[urban_mask] = [0, 0, 255]

        self.processed_images.append(("Color-Coded Objects", color_img))
        self.update_display()

        veg_percent = np.mean(veg_mask) * 100
        water_percent = np.mean(water_mask) * 100
        urban_percent = np.mean(urban_mask) * 100

        self.report_text.insert(tk.END, "Color Object Detection:\n")
        self.report_text.insert(tk.END, f" - Vegetation (Green): {veg_percent:.2f}%\n")
        self.report_text.insert(tk.END, f" - Water (Blue): {water_percent:.2f}%\n")
        self.report_text.insert(tk.END, f" - Urban (Red): {urban_percent:.2f}%\n")

    def save_report(self):
        if not self.report_text.get("1.0", tk.END).strip():
            messagebox.showinfo("Info", "No report to save.")
            return
        file_path = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Text Files", "*.txt")])
        if not file_path:
            return
        with open(file_path, "w") as f:
            f.write("Universal Satellite/Space Image Analysis Report\n")
            f.write(f"Date: {datetime.now()}\n")
            f.write(f"Image: {self.image_path}\n")
            f.write(f"Image origin: {self.image_origin}\n\n")
            f.write(self.report_text.get("1.0", tk.END))
        messagebox.showinfo("Saved", f"Report saved to {file_path}")

if __name__ == '__main__':
    root = tk.Tk()
    app = SatelliteImageAnalyzer(root)
    root.mainloop()