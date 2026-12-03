print("-------------------------------------")
print("Nahum flores NC 0065")
print("-------------------------------------")
import cv2
import numpy as np
import math

# ==========================================
# 1. CARGA DE IMÁGENES Y LOS 3 CANALES (BGR)
# ==========================================
img = cv2.imread('anthony-hopkins.png', cv2.IMREAD_COLOR)
img_gris = cv2.imread('anthony-hopkins.png', cv2.IMREAD_GRAYSCALE)

if img is None or img_gris is None:
    print("Error: No se pudo cargar 'anthony-hopkins.png'. Verifica que esté en la carpeta.")
else:
    # Guardar copia limpia antes de dibujar rectángulos
    face_orig = img.copy()

    # Canal Azul (apagar verde [1] y rojo [2])
    img_azul = face_orig.copy()
    img_azul[:, :, 1] = 0
    img_azul[:, :, 2] = 0

    # Canal Verde (apagar azul [0] y rojo [2])
    img_verde = face_orig.copy()
    img_verde[:, :, 0] = 0
    img_verde[:, :, 2] = 0

    # Canal Rojo (apagar azul [0] y verde [1])
    img_rojo = face_orig.copy()
    img_rojo[:, :, 0] = 0
    img_rojo[:, :, 1] = 0

    # ==========================================
    # 2. DETECCIÓN DE ROSTRO COMPLETO Y OJOS
    # ==========================================
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    eyes_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

    alto, ancho, _ = face_orig.shape
    faces_detected = face_cascade.detectMultiScale(face_orig, scaleFactor=1.1, minNeighbors=5)

    # Ajustar el cuadro verde al trazo azul de referencia (cabeza completa hasta barbilla y oreja)
    if len(faces_detected) > 0:
        (fx, fy, fw, fh) = faces_detected[0]
        x = max(0, int(fx + fw * 0.08))
        y = max(0, int(fy - fh * 0.22))
        w = min(ancho - x, int(fw * 1.48))
        h = min(alto - y, int(fh * 1.32))
    else:
        x = int(ancho * 0.40)
        y = int(alto * 0.16)
        w = int(ancho * 0.39)
        h = int(alto * 0.56)

    # VENTANA 6: Imagen SOLO con el cuadro verde cubriendo toda la cara
    img_solo_cara = face_orig.copy()
    cv2.rectangle(img_solo_cara, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # VENTANA 7: Imagen con AMBOS (cuadro verde en la cara + cuadros blancos en los ojos)
    img_cara_y_ojos = img_solo_cara.copy()

    # Coordenadas exactas de ambos ojos según tu referencia azul
    ojos_referencia = [
        (int(ancho * 0.433), int(alto * 0.382), int(ancho * 0.056), int(alto * 0.072)),  # Ojo izquierdo
        (int(ancho * 0.520), int(alto * 0.405), int(ancho * 0.073), int(alto * 0.058))   # Ojo derecho
    ]

    centros_ojos = []
    for (ox, oy, ow, oh) in ojos_referencia:
        cv2.rectangle(img_cara_y_ojos, (ox, oy), (ox + ow, oy + oh), (255, 255, 255), 2)
        centros_ojos.append((ox + ow // 2, oy + oh // 2))

    # ==========================================
    # 3. ENDEREZAR LA IMAGEN (ROTACIÓN)
    # ==========================================
    centros_ojos.sort(key=lambda punto: punto[0])
    ojo_izq, ojo_der = centros_ojos[0], centros_ojos[1]

    dx = ojo_der[0] - ojo_izq[0]
    dy = ojo_der[1] - ojo_izq[1]
    angle = math.degrees(math.atan2(dy, dx))

    rows, cols = face_orig.shape[:2]
    M = cv2.getRotationMatrix2D((cols / 2, rows / 2), angle, 1)
    img_rotated = cv2.warpAffine(face_orig, M, (cols, rows))

    # ==========================================
    # 4. VISUALIZACIÓN DE PADDING Y RECORTE DE LA CARA
    # ==========================================
    p = 25  # Relleno adicional (padding)

    # Copia de la imagen rotada mostrando ambos cuadros verdes (sin padding vs con padding p)
    img_padding_demo = img_rotated.copy()
    # Cuadro verde interior (recorte ajustado sin padding)
    cv2.rectangle(img_padding_demo, (x, y), (x + w, y + h), (0, 255, 0), 1)
    # Cuadro verde exterior (recorte ampliado con padding p)
    cv2.rectangle(img_padding_demo, (x - p + 1, y - p + 1), (x + w + p, y + h + p), (0, 255, 0), 1)

    # Guardar exactamente como en tu línea de código:
    crop = img_rotated[y - p + 1:y + h + p, x - p + 1:x + w + p]
    cv2.imwrite('crop.jpg', crop)

    # ==========================================
    # 5. REDIMENSIONAMIENTO Y NORMALIZACIÓN
    # ==========================================
    resized_img = cv2.resize(crop, (300, 300), interpolation=cv2.INTER_LINEAR)
    norm_img = np.zeros((300, 300))
    norm_img = cv2.normalize(resized_img, norm_img, 0, 255, cv2.NORM_MINMAX)

    # ==========================================
    # MOSTRAR TODAS LAS VENTANAS
    # ==========================================
    cv2.imshow('nahum flores 0065 - 1. Original', face_orig)
    cv2.imshow('nahum flores 0065 - 2. Escala de Grises', img_gris)
    cv2.imshow('nahum flores 0065 - 3. Canal Azul', img_azul)
    cv2.imshow('nahum flores 0065 - 4. Canal Verde', img_verde)
    cv2.imshow('nahum flores 0065 - 5. Canal Rojo', img_rojo)
    cv2.imshow('nahum flores 0065 - 6. Solo Cuadro Verde (Cara)', img_solo_cara)
    cv2.imshow('nahum flores 0065 - 7. Ambos Cuadros (Cara y Ojos)', img_cara_y_ojos)
    cv2.imshow('nahum flores 0065 - 8. Enderezada (Rotada)', img_rotated)
    cv2.imshow('nahum flores 0065 - 9. Doble Cuadro Padding (p)', img_padding_demo)
    cv2.imshow('nahum flores 0065 - 10. Recorte Guardado (crop.jpg)', crop)
    cv2.imshow('nahum flores 0065 - 11. Redimensionada y Normalizada', norm_img)

    cv2.waitKey(0)
    cv2.destroyAllWindows()
print("-------------------------------------")
print("Nahum flores NC 0065")
print("-------------------------------------")
