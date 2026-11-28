# Real-Time Face Detection and Recognition System for Access Control

**Prepared by: Barsha Dolai**

## Google Colab
Open `Barsha_Dolai_Face_Recognition.ipynb` in Google Colab and run the cells from top to bottom. When prompted, upload the two detector files (`opencv_face_detector.pbtxt` and `opencv_face_detector_uint8.pb`) from the `face rcognasan projact final` folder, then upload training and test photos for a consenting person.

## Notes
- The Colab notebook uses uploaded images because the original desktop webcam calls (`cv2.VideoCapture(0)` and `cv2.imshow()`) do not work unchanged in hosted Colab.
- The original desktop Python script and supporting assets are retained in the project folder.
- The existing sample dataset contains other sample names; it has not been relabelled as Barsha because that would incorrectly identify other people's photos.
- Use only images with permission. This is an academic demonstration, not a dependable real-world access-control/security system.
