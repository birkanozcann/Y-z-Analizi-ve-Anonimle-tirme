import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time


def _opencv_kontrol_komutu():
    return (
        "import cv2, numpy; "
        "assert hasattr(cv2, 'CascadeClassifier'); "
        "assert hasattr(cv2, 'imdecode'); "
        "assert hasattr(cv2, 'imencode'); "
        "assert hasattr(cv2, 'cvtColor'); "
        "assert hasattr(cv2, 'equalizeHist'); "
        "assert hasattr(cv2, 'GaussianBlur'); "
        "assert hasattr(cv2, 'data') and hasattr(cv2.data, 'haarcascades')"
    )


def _opencv_saglam_mi():
    try:
        sonuc = subprocess.run(
            [sys.executable, "-c", _opencv_kontrol_komutu()],
            cwd=tempfile.gettempdir(),
            capture_output=True,
            text=True,
            timeout=60,
        )
        return sonuc.returncode == 0
    except Exception:
        return False


def _opencv_bilgi_al():
    kod = (
        "import cv2; "
        "print('SURUM:', getattr(cv2, '__version__', 'YOK')); "
        "print('DOSYA:', getattr(cv2, '__file__', 'YOK')); "
        "print('YOL:', getattr(cv2, '__path__', 'YOK')); "
        "print('CASCADE:', hasattr(cv2, 'CascadeClassifier'))"
    )
    try:
        sonuc = subprocess.run(
            [sys.executable, "-c", kod],
            cwd=tempfile.gettempdir(),
            capture_output=True,
            text=True,
            timeout=60,
        )
        cikti = (sonuc.stdout or "").strip()
        hata = (sonuc.stderr or "").strip()
        return f"{cikti}\n{hata}".strip()
    except Exception as e:
        return str(e)


def _ortami_hazirla(betik_dizini):
    if _opencv_saglam_mi():
        return

    print(f"[BILGI] OpenCV eksik veya bozuk, onariliyor: {sys.executable}")

    pip_kontrol = subprocess.run(
        [sys.executable, "-m", "pip", "--version"],
        capture_output=True,
        text=True,
    )
    if pip_kontrol.returncode != 0:
        subprocess.check_call([sys.executable, "-m", "ensurepip", "--upgrade"])

    # Çakışan veya yarım kalmış tüm OpenCV paketlerini kaldır
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "uninstall",
            "-y",
            "opencv-python",
            "opencv-contrib-python",
            "opencv-python-headless",
            "opencv-contrib-python-headless",
        ],
        check=False,
    )

    # CascadeClassifier içeren temiz OpenCV kurulumu
    kurulum = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-cache-dir",
            "opencv-python>=4.5,<5",
        ],
        check=False,
    )
    if kurulum.returncode != 0:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--no-cache-dir", "opencv-python"]
        )

    # NumPy bozuk veya eksik kaldıysa onar
    numpy_kontrol = subprocess.run(
        [sys.executable, "-c", "import numpy; assert hasattr(numpy, 'frombuffer')"],
        cwd=tempfile.gettempdir(),
        capture_output=True,
        timeout=60,
    )
    if numpy_kontrol.returncode != 0:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-cache-dir",
                "--force-reinstall",
                "numpy",
            ],
            check=False,
        )

    importlib.invalidate_caches()

    if not _opencv_saglam_mi():
        bilgi = _opencv_bilgi_al()
        golgeler = [
            os.path.join(betik_dizini, ad)
            for ad in ("cv2.py", "cv2", "numpy.py", "numpy")
            if os.path.exists(os.path.join(betik_dizini, ad))
        ]
        ek_uyari = f"\nKlasordeki cakisan dosya/klasor: {golgeler}" if golgeler else ""
        raise RuntimeError(
            "OpenCV otomatik onarimdan sonra da saglam yuklenemedi.\n"
            f"Python: {sys.executable}\n{bilgi}{ek_uyari}\n"
            "YOL satirinda bir 'cv2' klasoru gorunuyorsa onu elle silip kodu tekrar calistir."
        )


_BETIK_DIZINI = os.path.dirname(os.path.abspath(__file__))
_ortami_hazirla(_BETIK_DIZINI)

# Aynı klasörde 'cv2' veya 'numpy' adlı dosya/klasör varsa çakışmayı önle
_eski_sys_path = list(sys.path)
_normalize_betik = os.path.normcase(os.path.abspath(_BETIK_DIZINI))
sys.path = [
    p for p in sys.path if os.path.normcase(os.path.abspath(p)) != _normalize_betik
]
try:
    import cv2
    import numpy as np
finally:
    sys.path = _eski_sys_path


def gorsel_oku(yol):
    """Türkçe karakter içeren Windows yollarında da güvenli görüntü okuma yapar."""
    if not os.path.isfile(yol):
        raise FileNotFoundError(f"Görüntü bulunamadı: {yol}")
    with open(yol, "rb") as f:
        veri = np.frombuffer(f.read(), dtype=np.uint8)
    if veri.size == 0:
        return None
    return cv2.imdecode(veri, cv2.IMREAD_COLOR)


def gorsel_kaydet(yol, goruntu, kalite=95):
    """Türkçe karakter içeren Windows yollarında da güvenli görüntü kaydetme yapar."""
    uzanti = os.path.splitext(yol)[1] or ".jpg"
    parametreler = (
        [cv2.IMWRITE_JPEG_QUALITY, kalite]
        if uzanti.lower() in (".jpg", ".jpeg")
        else []
    )
    basarili, tampon = cv2.imencode(uzanti, goruntu, parametreler)
    if not basarili:
        raise IOError(f"Görüntü kodlanamadı: {yol}")
    with open(yol, "wb") as f:
        f.write(tampon.tobytes())


def _cascade_yukle(dosya_adi):
    """XML modelini yükler; yol karakterleri sorun çıkarırsa geçici klasörden dener."""
    kaynak = os.path.join(cv2.data.haarcascades, dosya_adi)
    if not os.path.isfile(kaynak):
        raise FileNotFoundError(f"Haar model dosyası bulunamadı: {kaynak}")

    model = cv2.CascadeClassifier(kaynak)
    if model.empty():
        gecici_yol = os.path.join(tempfile.gettempdir(), dosya_adi)
        shutil.copy2(kaynak, gecici_yol)
        model = cv2.CascadeClassifier(gecici_yol)

    if model.empty():
        raise RuntimeError(f"Model yüklenemedi: {kaynak}")
    return model


def modelleri_yukle():
    """Haar Cascade yüz ve göz modellerini yükler."""
    yuz_modeli = _cascade_yukle("haarcascade_frontalface_default.xml")
    goz_modeli = _cascade_yukle("haarcascade_eye_tree_eyeglasses.xml")
    return yuz_modeli, goz_modeli


def iou_hesapla(kutu1, kutu2):
    """İki dikdörtgen kutu (x, y, w, h) arasındaki IoU (kesişim/birleşim) oranını hesaplar."""
    x1, y1, w1, h1 = kutu1
    x2, y2, w2, h2 = kutu2

    kx1 = max(x1, x2)
    ky1 = max(y1, y2)
    kx2 = min(x1 + w1, x2 + w2)
    ky2 = min(y1 + h1, y2 + h2)

    kesisim = max(0, kx2 - kx1) * max(0, ky2 - ky1)
    birlesim = (w1 * h1) + (w2 * h2) - kesisim
    return kesisim / birlesim if birlesim > 0 else 0.0


def cift_tespitleri_temizle(kutular, esik=0.35, max_adet=None):
    """Çakışan kutuları eler; max_adet verilirse en büyük N kutuyu seçip x'e göre sıralar."""
    if len(kutular) == 0:
        return []
    sirali = sorted(kutular, key=lambda k: k[2] * k[3], reverse=True)
    secilenler = []
    for kutu in sirali:
        if all(iou_hesapla(kutu, mevcut) < esik for mevcut in secilenler):
            secilenler.append(tuple(int(v) for v in kutu))
            if max_adet is not None and len(secilenler) >= max_adet:
                break
    return sorted(secilenler, key=lambda k: k[0])


def serit_yazi_ciz(goruntu, metin, renk, serit_yukseklik=42, max_olcek=0.7):
    """Görüntü üstüne genişliğe sığacak şekilde ölçeklenen bilgi şeridi çizer."""
    yukseklik, genislik = goruntu.shape[:2]
    serit_h = max(1, min(serit_yukseklik, yukseklik))
    cv2.rectangle(goruntu, (0, 0), (genislik, serit_h), renk, -1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    kalinlik = 2
    olcek = max_olcek
    kullanilabilir_genislik = max(50, genislik - 32)

    (metin_g, metin_y), _ = cv2.getTextSize(metin, font, olcek, kalinlik)
    if metin_g > kullanilabilir_genislik:
        olcek = max(0.35, olcek * (kullanilabilir_genislik / metin_g))
        kalinlik = 1 if olcek < 0.5 else 2
        (metin_g, metin_y), _ = cv2.getTextSize(metin, font, olcek, kalinlik)

    y_konum = (serit_h + metin_y) // 2
    cv2.putText(
        goruntu,
        metin,
        (16, y_konum),
        font,
        olcek,
        (255, 255, 255),
        kalinlik,
        cv2.LINE_AA,
    )


def goruntu_analiz_et(
    gorsel_yolu,
    cikti_klasoru,
    min_neighbors=10,
    yuz_modeli=None,
    goz_modeli=None,
):
    """Bir görüntüde yüz ve göz tespiti yapar, analiz ve KVKK anonim çıktıları üretir."""
    os.makedirs(cikti_klasoru, exist_ok=True)
    dosya_adi = os.path.splitext(os.path.basename(gorsel_yolu))[0]
    serit_yukseklik = 42

    if yuz_modeli is None or goz_modeli is None:
        yuz_modeli, goz_modeli = modelleri_yukle()

    t0 = time.perf_counter()
    t_okuma_bas = time.perf_counter()
    goruntu = gorsel_oku(gorsel_yolu)
    okuma_sure_ms = (time.perf_counter() - t_okuma_bas) * 1000
    if goruntu is None:
        raise ValueError(f"Görüntü okunamadı veya bozuk: {gorsel_yolu}")

    yukseklik, genislik = goruntu.shape[:2]
    toplam_piksel = yukseklik * genislik

    # 1. Ön işleme: Gri tonlama ve histogram eşitleme
    t_gri_bas = time.perf_counter()
    gri = cv2.cvtColor(goruntu, cv2.COLOR_BGR2GRAY)
    gri_esit = cv2.equalizeHist(gri)
    gri_sure_ms = (time.perf_counter() - t_gri_bas) * 1000

    # 2. Yüz tespiti + IoU tabanlı çakışma temizliği
    t_yuz_bas = time.perf_counter()
    ham_yuzler = yuz_modeli.detectMultiScale(
        gri_esit,
        scaleFactor=1.1,
        minNeighbors=min_neighbors,
        minSize=(80, 80),
    )
    yuzler = cift_tespitleri_temizle(ham_yuzler, esik=0.35)
    yuz_sure_ms = (time.perf_counter() - t_yuz_bas) * 1000

    analiz_gorsel = goruntu.copy()
    anonim_gorsel = goruntu.copy()

    # 3. Göz tespiti (yalnızca tespit edilen yüz ROI bölgelerinde) ve anonimleştirme
    t_goz_bas = time.perf_counter()
    toplam_goz = 0
    toplam_yuz_alani = 0
    yuz_detaylari = []

    elenen_sahte_pozitif = 0
    gecerli_sayac = 0
    for (x, y, w, h) in yuzler:
        # Koordinatları görüntü sınırları içinde tut
        x = max(0, x)
        y = max(0, y)
        w = min(w, genislik - x)
        h = min(h, yukseklik - y)
        if w <= 0 or h <= 0:
            continue

        roi_gri = gri_esit[y : y + int(h * 0.65), x : x + w]
        if roi_gri.size == 0:
            elenen_sahte_pozitif += 1
            continue

        ham_gozler = goz_modeli.detectMultiScale(
            roi_gri, scaleFactor=1.08, minNeighbors=6, minSize=(18, 18)
        )
        gozler = cift_tespitleri_temizle(ham_gozler, esik=0.3, max_adet=2)

        # İkinci aşama doğrulama: en az 1 göz bulunmayan aday kutuları yanlış pozitif olarak ele
        if len(gozler) == 0:
            elenen_sahte_pozitif += 1
            continue

        gecerli_sayac += 1
        i = gecerli_sayac
        toplam_yuz_alani += w * h
        toplam_goz += len(gozler)

        # Analiz çıktısına yeşil yüz kutusu ve şeritle çakışmayan etiket çiz
        cv2.rectangle(analiz_gorsel, (x, y), (x + w, y + h), (46, 204, 113), 3)
        etiket = f"Yuz {i} ({len(gozler)}G)"
        (etiket_g, etiket_y), taban = cv2.getTextSize(
            etiket, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
        )
        kutu_yukseklik = etiket_y + taban + 12
        kutu_x2 = min(genislik, x + etiket_g + 12)
        if y - kutu_yukseklik >= serit_yukseklik:
            etiket_y1 = y - kutu_yukseklik
            etiket_y2 = y
        else:
            etiket_y1 = max(serit_yukseklik, y)
            etiket_y2 = min(yukseklik, etiket_y1 + kutu_yukseklik)
        etiket_y1 = max(0, min(yukseklik - 1, etiket_y1))
        etiket_y2 = max(etiket_y1 + 1, min(yukseklik, etiket_y2))

        cv2.rectangle(
            analiz_gorsel,
            (x, etiket_y1),
            (kutu_x2, etiket_y2),
            (46, 204, 113),
            -1,
        )
        cv2.putText(
            analiz_gorsel,
            etiket,
            (x + 6, max(etiket_y1 + 1, etiket_y2 - taban - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        # Göz kutularını mavi olarak çiz
        for gx, gy, gw, gh in gozler:
            cv2.rectangle(
                analiz_gorsel,
                (x + gx, y + gy),
                (x + gx + gw, y + gy + gh),
                (235, 160, 30),
                2,
            )

        # Anonimleştirme çıktısına boyutla orantılı Gauss bulanıklaştırma uygula
        yuz_bolgesi = anonim_gorsel[y : y + h, x : x + w]
        cekirdek = max(31, (min(w, h) // 3) | 1)
        sigma = max(30, cekirdek // 3)
        bulanik = cv2.GaussianBlur(yuz_bolgesi, (cekirdek, cekirdek), sigma)
        anonim_gorsel[y : y + h, x : x + w] = bulanik
        cv2.rectangle(anonim_gorsel, (x, y), (x + w, y + h), (110, 118, 15), 2)

        yuz_detaylari.append(
            {
                "id": i,
                "x": x,
                "y": y,
                "w": w,
                "h": h,
                "tespit_edilen_goz": len(gozler),
            }
        )

    goz_ve_blur_sure_ms = (time.perf_counter() - t_goz_bas) * 1000
    toplam_sure_ms = (time.perf_counter() - t0) * 1000

    # Çıktı görüntülerine genişliğe sığan bilgi şeridi ekle
    serit_yazi_ciz(
        analiz_gorsel,
        f"Analiz Modu | Yuz: {gecerli_sayac} | Goz: {toplam_goz} | Elenen: {elenen_sahte_pozitif} | Sure: {toplam_sure_ms:.1f} ms",
        (102, 59, 13),
        serit_yukseklik=serit_yukseklik,
    )
    serit_yazi_ciz(
        anonim_gorsel,
        f"KVKK Anonimlestirme Modu | Maskelenen Yuz: {gecerli_sayac}",
        (110, 118, 15),
        serit_yukseklik=serit_yukseklik,
    )

    analiz_yolu = os.path.join(cikti_klasoru, f"analiz_{dosya_adi}.jpg")
    anonim_yolu = os.path.join(cikti_klasoru, f"anonim_{dosya_adi}.jpg")
    gorsel_kaydet(analiz_yolu, analiz_gorsel)
    gorsel_kaydet(anonim_yolu, anonim_gorsel)

    return {
        "gorsel": os.path.basename(gorsel_yolu),
        "cozunurluk": f"{genislik}x{yukseklik}",
        "ham_aday_kutu": len(yuzler),
        "elenen_yanlis_pozitif": elenen_sahte_pozitif,
        "tespit_edilen_yuz": gecerli_sayac,
        "tespit_edilen_goz": toplam_goz,
        "yuz_kapsama_yuzde": round((toplam_yuz_alani / toplam_piksel) * 100, 2),
        "asama_sureleri_ms": {
            "goruntu_okuma": round(okuma_sure_ms, 2),
            "on_isleme": round(gri_sure_ms, 2),
            "yuz_tespiti": round(yuz_sure_ms, 2),
            "goz_ve_anonimlestirme": round(goz_ve_blur_sure_ms, 2),
            "toplam": round(toplam_sure_ms, 2),
        },
        "yuz_detaylari": yuz_detaylari,
        "ciktilar": {
            "analiz": analiz_yolu,
            "anonim": anonim_yolu,
        },
    }


if __name__ == "__main__":
    cikti_klasoru = os.path.join(_BETIK_DIZINI, "ciktilar")
    yuz_modeli, goz_modeli = modelleri_yukle()

    gorseller = [
        ("deneme yüz.jpg", 10),
        ("denme yüz 2.jpg", 8),
    ]
    tum_sonuclar = []
    for dosya_adi, mn in gorseller:
        yol = os.path.join(_BETIK_DIZINI, dosya_adi)
        if os.path.isfile(yol):
            sonuc = goruntu_analiz_et(
                yol,
                cikti_klasoru=cikti_klasoru,
                min_neighbors=mn,
                yuz_modeli=yuz_modeli,
                goz_modeli=goz_modeli,
            )
            tum_sonuclar.append(sonuc)
            print(
                f"[TAMAM] {sonuc['gorsel']} -> Yuz: {sonuc['tespit_edilen_yuz']}, "
                f"Goz: {sonuc['tespit_edilen_goz']}, "
                f"Kapsama: %{sonuc['yuz_kapsama_yuzde']}, "
                f"Sure: {sonuc['asama_sureleri_ms']['toplam']} ms"
            )
        else:
            print(f"[UYARI] Dosya bulunamadı: {yol}")

    rapor_yolu = os.path.join(_BETIK_DIZINI, "proje_sonuclari.json")
    with open(rapor_yolu, "w", encoding="utf-8") as f:
        json.dump(tum_sonuclar, f, ensure_ascii=False, indent=2)
    print(f"Rapor JSON dosyası '{rapor_yolu}' olarak kaydedildi.")
    