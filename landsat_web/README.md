# Landsat Studio
Local Python web application. Open a terminal in this folder, then run:

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m streamlit run app.py

Upload the original bands and both QA files from one Landsat Collection 2 Level-2 scene. MTL is optional; standard Level-2 scale and offset are built in. Select a processing operation. Default output is a downsampled preview GeoTIFF; enable full resolution for scientific pixel-level analysis. Full-resolution processing can require several GB of RAM. QA masking is conservative. RGB is a display stretch, not a reflectance product. No external server, mosaicking, DEM processing or basin clipping is included in this initial version. TIFF filenames must retain original .TIF suffix. 
