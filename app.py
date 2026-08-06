# This is the MAIN web application
# It handles the website, file uploads, and shows the scanned document

from flask import Flask, render_template, request, send_file
from transfomer import four_point_transform
from skimage.filters import threshold_local
import cv2
import imutils
import numpy as np
import os
import uuid

# Create the web app
app = Flask(__name__)

# Set up the folder where uploaded files will be saved
UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Create the uploads folder if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# This function does the actual document scanning
def scan_document(image_path):
    # Read the image from the file path
    image = cv2.imread(image_path)
    
    # Calculate the ratio of original height to new height (500 pixels)
    ratio = image.shape[0] / 500.0
    orig = image.copy()
    
    # Resize the image to make processing faster
    image = imutils.resize(image, height=500)
    
    # Convert to grayscale (black and white)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Blur the image to reduce noise
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Detect edges in the image
    edged = cv2.Canny(gray, 75, 200)
    
    # Find the outlines (contours) in the image
    cnts = cv2.findContours(edged.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)
    
    # Sort contours by area (largest first) and keep the top 5
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:5]
    
    # Find the contour that has exactly 4 corners (our document)
    screenCnt = None
    for c in cnts:
        # Calculate the perimeter of the contour
        peri = cv2.arcLength(c, True)
        
        # Approximate the contour to a simpler shape
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        
        # If we found 4 corners, this is our document
        if len(approx) == 4:
            screenCnt = approx
            break
    
    # If no document was found, show an error
    if screenCnt is None:
        raise ValueError("Could not find the document outline. Please ensure the document is the main subject and is rectangular.")
    
    # Apply perspective transform to get a top-down view
    warped = four_point_transform(orig, screenCnt.reshape(4, 2) * ratio)
    
    # Convert to grayscale
    warped = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    
    # Apply threshold to get the black and white paper effect
    T = threshold_local(warped, 11, offset=10, method="gaussian")
    warped = (warped > T).astype("uint8") * 255
    
    # Save the scanned image with a unique filename
    scanned_filename = f"scanned_{uuid.uuid4().hex}.png"
    scanned_path = os.path.join(app.config['UPLOAD_FOLDER'], scanned_filename)
    cv2.imwrite(scanned_path, warped)
    
    # Return the path to the scanned image
    return scanned_path

# This is the main page of the website
@app.route('/', methods=['GET', 'POST'])
def index():
    # If the user submitted a form (POST request)
    if request.method == 'POST':
        # Check if a file was uploaded
        if 'file' not in request.files:
            return render_template('index.html', error='No file selected')
        
        file = request.files['file']
        
        # If no file was selected
        if file.filename == '':
            return render_template('index.html', error='No file selected')
        
        # If we have a file, process it
        if file:
            # Save the uploaded file with a unique name
            upload_filename = f"upload_{uuid.uuid4().hex}.jpg"
            upload_path = os.path.join(app.config['UPLOAD_FOLDER'], upload_filename)
            file.save(upload_path)
            
            try:
                # Scan the document
                scanned_path = scan_document(upload_path)
                
                # Send the scanned image back to the user
                return send_file(scanned_path, as_attachment=False, mimetype='image/png')
            except ValueError as e:
                # Show error if scanning fails
                return render_template('index.html', error=str(e))
            except Exception as e:
                # Show any other errors
                return render_template('index.html', error=f'An error occurred: {str(e)}')
    
    # Show the upload form (GET request)
    return render_template('index.html', error=None)

# At the top of app.py, add this import
import os

# Then in your app initialization, add these lines
app = Flask(__name__)

# Make sure templates folder exists
if not os.path.exists('templates'):
    os.makedirs('templates')
    print("Created templates folder")

# Check if index.html exists
if not os.path.exists('templates/index.html'):
    print("WARNING: index.html not found in templates folder!")
    print(f"Current directory: {os.getcwd()}")
    print(f"Files in current directory: {os.listdir('.')}")

# Start the web application
if __name__ == '__main__':
    app.run(debug=True)