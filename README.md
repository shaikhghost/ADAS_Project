# Intelligent ADAS: Real-Time Dual-AI Hazard & Blindspot Detection System

An edge-optimized Computer Vision system designed for the Raspberry Pi 5. This Advanced Driver Assistance System (ADAS) runs dual neural networks concurrently to classify dynamic obstacles (traffic/pedestrians) and static road hazards (potholes), providing instant visual alerts when objects enter the vehicle's critical driving path.

## 🚀 Key Features
- **Dual-Ensemble Architecture:** Utilizes parallel YOLOv8 engines to separate Traffic/Pedestrian tracking from Pothole detection, ensuring high confidence scores without model dilution.
- **Dynamic Blindspot Filtering:** Implements an algorithmic Region of Interest (ROI) using 2D spatial mapping (`cv2.pointPolygonTest`). Hazards outside the vehicle's trajectory are visually tracked but muted to prevent driver alert fatigue.
- **Edge-Optimized:** Built and deployed on a Raspberry Pi 5 (8GB) utilizing the official MIPI CSI Camera Module for ultra-low latency inference.

## 🛠️ Hardware Specifications
- **Processing Core:** Raspberry Pi 5 (8GB RAM) - 64-bit quad-core Arm Cortex-A76
- **Vision Sensor:** Official Raspberry Pi Camera Module (MIPI CSI interface)
- **OS:** Raspberry Pi OS (Bookworm - 64-bit)

## 📦 Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/shaikhghost/ADAS_Project.git](https://github.com/shaikhghost/ADAS_Project.git)
   cd ADAS_Project
2. **Create a virtual environment (Required for Pi OS Bookworm):**
   ```bash
    python -m venv env
    source env/bin/activate
3. **Install dependencies:**
   ```bash
    pip install -r requirements.txt
4. **Run the system:**
   ```bash
    python final_adas.py

🧠 System Architecture
1. Frame Capture: Pipeline reads direct hardware stream from the Raspberry Pi Camera.

2. Spatial Mapping: A virtual "Blindspot Zone" is mathematically mapped onto the lower-center of the frame.

3. Inference: YOLOv8 extracts bounding boxes for Persons, Vehicles, and Potholes concurrently.

4. Coordinate Verification: System calculates the bottom-center (x, y) coordinate of detected objects. If (x, y) intersects the Blindspot Zone, a master warning flag is triggered.
