from . import app  
from flask import request, render_template, url_for, jsonify
import cv2
import numpy as np
from PIL import Image
import string
import random
import os
import dlib

# This file is part of the app package and should not be run directly.
# Start the application from the project root using run.py, for example:
#   python run.py
# Directly running app/views.py will fail because the package import path
# is not set up correctly in that mode.

# Adding path to config
app.config['INITIAL_FILE_UPLOAD'] = 'app/static/uploads'
app.config['RESULTS_FOLDER'] = 'app/static/results'

shape_predictor_68_face_landmarks = 'app/static/dat/shape_predictor_68_face_landmarks.dat'

def get_array_img(img):
    image = Image.open(img)  # open the image file and load it into a PIL Image object
    image  = image.resize((300,300))  # resize the image to 300x300 pixels for consistent processing
    image_arr = np.array(image)  # convert the resized PIL Image into a NumPy array
    return image_arr  # return the image data as a NumPy array for further use

def extract_index_nparray(nparray):
    index = None  # start with no index found yet
    for num in nparray[0]:  # look at the first row of the array
        index = num  # set index to the first value in that row
        break  # stop after the first value, we only need one index
    return index  # return the extracted index

# route to home page
@app.route('/', methods=['GET', 'POST']) 
def index():

    # execute if request is get
    if request.method == 'GET':
        full_filename = 'images/white_bg.jpg'
        return render_template('index.html', source = full_filename, destination = full_filename, result = full_filename)
    
    # execute if request is post
    if request.method == 'POST':
        try:
            source_upload = request.files['source_image']  # get the uploaded source image from the form
            srcimagename = source_upload.filename  # get the filename of the uploaded source image
            destination_upload = request.files['destination_image']  # get the uploaded destination image from the form
            destimagename = destination_upload.filename  # get the filename of the uploaded destination image

            # generating unique name to save image
            letters = string.ascii_lowercase  # get all lowercase letters
            sname = ''.join(random.choice(letters) for i in range(10)) + '.png'
            sfull_filename = 'uploads/' + sname # create a unique filename for the source image
            dname = ''.join(random.choice(letters) for i in range(10)) + '.png'
            dfull_filename = 'uploads/' + dname # create a unique filename for the destination image
            rname = ''.join(random.choice(letters) for i in range(10)) + '.png'
            rfull_filename = 'results/' + rname # create a unique filename for the result image

            simg = Image.open(source_upload)  # open the uploaded source image as a PIL Image
            simg.save(os.path.join(app.config['INITIAL_FILE_UPLOAD'], sname))  # save the source image to the uploads directory
            dimg = Image.open(destination_upload)  # open the uploaded destination image as a PIL Image
            dimg.save(os.path.join(app.config['INITIAL_FILE_UPLOAD'], dname))  # save the destination image to the uploads directory

            img = get_array_img(source_upload) # convert the source image to a NumPy array
            img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) # convert the source image to grayscale for face detection
            mask = np.zeros_like(img_gray) # create a blank mask with the same dimensions as the grayscale image
            img2= get_array_img(destination_upload) # convert the destination image to a NumPy array
            img2_gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY) # convert the destination image to grayscale for face detection

            detector = dlib.get_frontal_face_detector() # initialize the dlib face detector
            predictor = dlib.shape_predictor(shape_predictor_68_face_landmarks) # load the dlib shape predictor for facial landmarks
            height, width, channels = img2.shape # get the dimensions of the destination image
            img2_new_face = np.zeros((height, width, channels), np.uint8) # create a blank image to hold the new face

            # face 1
            faces = detector(img_gray) # detect faces in the source image
            for face in faces: # loop through each detected face
                landmarks = predictor(img_gray, face) # get the facial landmarks for the detected face
                landmarks_points = [] # initialize a list to hold the landmark points
                for n in range(0, 68): # loop through all 68 facial landmarks
                    x = landmarks.part(n).x # get the x-coordinate of the landmark
                    y = landmarks.part(n).y # get the y-coordinate of the landmark
                    landmarks_points.append((x, y)) # add the landmark point to the list
                points = np.array(landmarks_points, np.int32) # convert the list of landmark points to a NumPy array
                convexhull = cv2.convexHull(points) # compute the convex hull of the landmark points
                cv2.fillConvexPoly(mask, convexhull, 255) # fill the convex hull area on the mask with white

                face_image_1 = cv2.bitwise_and(img, img, mask=mask) # extract the face region from the source image using the mask

                #Delaunay triangulation
                rect = cv2.boundingRect(convexhull) # get the bounding rectangle of the convex hull
                subdiv = cv2.Subdiv2D(rect) # create a Subdiv2D object for Delaunay triangulation
                subdiv.insert(landmarks_points) # insert the landmark points into the Subdiv2D  object
                triangles = subdiv.getTriangleList() # get the list of triangles from the Delaunay triangulation
                triangles = np.array(triangles, dtype=np.int32) # convert the list of triangles to a NumPy array

                indexes_triangles = [] # initialize a list to hold the indices of the triangle vertices
                for t in triangles: # loop through each triangle    
                    pt1 = (t[0], t[1]) # get the first vertex of the triangle
                    pt2 = (t[2], t[3]) # get the second vertex of the triangle
                    pt3 = (t[4], t[5]) # get the third vertex of the triangle

                    index_pt1 = np.where((points == pt1).all(axis=1)) # find the index of the first vertex in the landmark points
                    index_pt1 = extract_index_nparray(index_pt1) # extract the index from the array

                    index_pt2 = np.where((points == pt2).all(axis=1)) # find the index of the second vertex in the landmark points
                    index_pt2 = extract_index_nparray(index_pt2) # extract the index from the array

                    index_pt3 = np.where((points == pt3).all(axis=1)) # find the index of the third vertex in the landmark points
                    index_pt3 = extract_index_nparray(index_pt3) # extract the index from the array

                    if index_pt1 is not None and index_pt2 is not None and index_pt3 is not None: # check if all indices are valid
                        triangle = [index_pt1, index_pt2, index_pt3] # create a list of the triangle vertex indices
                        indexes_triangles.append(triangle) # add the triangle indices to the list

            # face 2
            faces2 = detector(img2_gray) # detect faces in the destination image
            for face in faces2: # loop through each detected face
                landmarks = predictor(img2_gray, face) # get the facial landmarks for the detected face
                landmarks_points2 = [] # initialize a list to hold the landmark points
                for n in range(0, 68): # loop through all 68 facial landmarks
                    x = landmarks.part(n).x # get the x-coordinate of the landmark
                    y = landmarks.part(n).y # get the y-coordinate of the landmark
                    landmarks_points2.append((x, y)) # add the landmark point to the list

                points2 = np.array(landmarks_points2, np.int32) # convert the list of landmark points to a NumPy array
                convexhull2 = cv2.convexHull(points2) # compute the convex hull of the landmark points
            lines_space_mask = np.zeros_like(img_gray) # create a blank mask for the lines between triangles
            lines_space_new_face = np.zeros_like(img2) # create a blank image to hold

            # Triangulation of both faces
            for triangle_index in indexes_triangles: # loop through each triangle defined by the indices
                tr1_pt1 = landmarks_points[triangle_index[0]] # get the first vertex of the triangle from the source landmarks
                tr1_pt2 = landmarks_points[triangle_index[1]] # get the second vertex of the triangle from the source landmarks
                tr1_pt3 = landmarks_points[triangle_index[2]] # get the third vertex of the triangle from the source landmarks
                triangle1 = np.array([tr1_pt1, tr1_pt2, tr1_pt3], np.int32) # create a NumPy array for the triangle vertices

                rect1 = cv2.boundingRect(triangle1) # get the bounding rectangle of the triangle
                (x, y, w, h) = rect1 # unpack the rectangle parameters

                cropped_triangle = img[y:y+h, x:x+w] # crop the triangle region from the source image
                cropped_tr1_mask = np.zeros((h, w), np.uint8) # create a blank mask for the cropped triangle


                points = np.array([[tr1_pt1[0] - x, tr1_pt1[1] - y], [tr1_pt2[0] - x, tr1_pt2[1] - y], [tr1_pt3[0] - x, tr1_pt3[1] - y]], np.int32) # adjust the triangle vertices to the cropped region

                cv2.fillConvexPoly(cropped_tr1_mask, points, 255) # fill the triangle area on the mask with white

                # lines spaces
                cv2.line(lines_space_mask, tr1_pt1, tr1_pt2, 255) # draw a line between the first and second vertices of the triangle on the mask
                cv2.line(lines_space_mask, tr1_pt2, tr1_pt3, 255) # draw a line between the second and third vertices of the triangle on the mask
                cv2.line(lines_space_mask, tr1_pt1, tr1_pt3, 255) # draw a line between the first and third vertices of the triangle on the mask        
                lines_space = cv2.bitwise_and(img, img, mask=lines_space_mask) # extract the lines between triangles from the source image using the mask

                # Triangulation of the second face
                tr2_pt1 = landmarks_points2[triangle_index[0]] # get the first vertex of the triangle from the destination landmarks
                tr2_pt2 = landmarks_points2[triangle_index[1]] # get the second vertex of the triangle from the destination landmarks
                tr2_pt3 = landmarks_points2[triangle_index[2]] # get the third vertex of the triangle from the destination landmarks
                triangle2 = np.array([tr2_pt1, tr2_pt2, tr2_pt3], np.int32) # create a NumPy array for the triangle vertices

                react2 = cv2.boundingRect(triangle2) # get the bounding rectangle of the triangle
                (x, y, w, h) = react2 # unpack the rectangle parameters
                cropped_tr2_mask = np.zeros((h, w), np.uint8) # create a blank mask for the cropped triangle    

                points2 = np.array([[tr2_pt1[0] - x, tr2_pt1[1] - y], [tr2_pt2[0] - x, tr2_pt2[1] - y], [tr2_pt3[0] - x, tr2_pt3[1] - y]], np.int32) # adjust the triangle vertices to the cropped region

                cv2.fillConvexPoly(cropped_tr2_mask, points2, 255) # fill the triangle area on the mask with white

                # Warp triangles
                points = np.float32(points) # convert the source triangle vertices to float32 for warping
                points2 = np.float32(points2) # convert the destination triangle vertices to float32
                M = cv2.getAffineTransform(points, points2) # compute the affine transformation matrix from the source triangle to the destination triangle
                warped_triangle = cv2.warpAffine(cropped_triangle, M, (w, h)) # warp the cropped triangle from the source image to the shape of the destination triangle
                warped_triangle = cv2.bitwise_and(warped_triangle, warped_triangle, mask=cropped_tr2_mask) # apply the mask to the warped triangle to keep only the triangle area      

                # Reconstructing destination face
                img2_new_face_rect_area = img2_new_face[y:y+h, x:x+w] # get the region of interest in the new face image corresponding to the destination triangle
                img2_new_face_rect_area_gray = cv2.cvtColor(img2_new_face_rect_area, cv2.COLOR_BGR2GRAY) # convert the region of interest to grayscale for masking
                _, mask_triangles_designed = cv2.threshold(img2_new_face_rect_area_gray, 1, 255, cv2.THRESH_BINARY_INV) # create an inverse binary mask for the region of interest
                warped_triangle = cv2.bitwise_and(warped_triangle, warped_triangle, mask=mask_triangles_designed) # apply the inverse mask to the warped triangle to keep only the triangle area

                img2_new_face_rect_area = cv2.add(img2_new_face_rect_area, warped_triangle) # add the warped triangle to the region of interest in the new face image
                img2_new_face[y:y+h, x:x+w] = img2_new_face_rect_area # place the modified region of interest back into the new face image

            # Face swapped (putting 1st face into 2nd face)
            img2_face_mask = np.zeros_like(img2_gray) # create a blank mask for the face area in the destination image
            img2_head_mask = cv2.fillConvexPoly(img2_face_mask, convexhull2, 255) # fill the convex hull of the destination face on the mask with white
            img2_face_mask = cv2.bitwise_not(img2_head_mask) # invert the mask to get the area outside the face

            img2_head_noface = cv2.bitwise_and(img2, img2, mask=img2_face_mask) # extract the area outside the face from the destination image using the mask
            result = cv2.add(img2_head_noface, img2_new_face) # combine the area outside the face with the new face to create the final result

            (x, y, w, h) = cv2.boundingRect(convexhull2) # get the bounding rectangle of the destination face
            center_face2 = (int((x + x + w) / 2), int((y + y + h) / 2)) # compute the center point of the destination face

            seamlessclone = cv2.seamlessClone(result, img2, img2_head_mask, center_face2, cv2.NORMAL_CLONE)

            result_image = Image.fromarray(seamlessclone, 'RGB') # convert the final result from a NumPy array back to a PIL Image
            result_image.save(os.path.join(app.config['RESULTS_FOLDER'], rname)) # save the final result image to the results directory

            return jsonify({'success': True, 'result_image_url': url_for('static', filename='results/' + rname)}) # return JSON response with the result image URL
            
        except Exception as e:
            # return error response if anything goes wrong
            return jsonify({'success': False, 'message': f'Error processing face swap: {str(e)}'}), 500
    

# Main Function
if __name__ == '__main__':
    app.run(debug=True)