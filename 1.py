import cv2

# Global variables for storing points
drawing = False
ix, iy = -1, -1
boxes = []

def draw_rectangle(event, x, y, flags, param):
    global ix, iy, drawing, boxes

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        cv2.rectangle(img, (ix, iy), (x, y), (0, 255, 0), 2)
        boxes.append((ix, iy, x, y))
        print(f"Box added: ({ix}, {iy}, {x}, {y})")

# Image path
image_path = '00061_jpg.rf.5945959ee672cb715cca2709111bdb55.jpg'
img = cv2.imread(image_path)
clone = img.copy()

cv2.namedWindow("Image")
cv2.setMouseCallback("Image", draw_rectangle)

while True:
    cv2.imshow("Image", img)
    key = cv2.waitKey(1) & 0xFF

    if key == ord("r"):  # reset
        img = clone.copy()
        boxes = []
    elif key == ord("q"):  # quit
        break

cv2.destroyAllWindows()

# Save coordinates to file
with open("bounding_boxes.txt", "w") as f:
    for box in boxes:
        f.write(f"{box[0]},{box[1]},{box[2]},{box[3]},label_name\n")
