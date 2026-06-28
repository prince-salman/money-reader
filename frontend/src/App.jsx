import React, { useRef, useState, useCallback, useEffect } from 'react';
import Webcam from 'react-webcam';
import * as tf from '@tensorflow/tfjs';
import * as mobilenet from '@tensorflow-models/mobilenet';
import * as knnClassifier from '@tensorflow-models/knn-classifier';
import { Camera, Volume2, Loader2, AlertCircle, Settings, X, Plus, BookOpen, RefreshCcw, Download, Upload, Trash2 } from 'lucide-react';
import './index.css';

const CLASSES = [
  { id: '100k_kertas', label: 'Kertas 100 Ribu', speech: 'Seratus Ribu Rupiah' },
  { id: '50k_kertas', label: 'Kertas 50 Ribu', speech: 'Lima Puluh Ribu Rupiah' },
  { id: '20k_kertas', label: 'Kertas 20 Ribu', speech: 'Dua Puluh Ribu Rupiah' },
  { id: '10k_kertas', label: 'Kertas 10 Ribu', speech: 'Sepuluh Ribu Rupiah' },
  { id: '5k_kertas', label: 'Kertas 5 Ribu', speech: 'Lima Ribu Rupiah' },
  { id: '2k_kertas', label: 'Kertas 2 Ribu', speech: 'Dua Ribu Rupiah' },
  { id: '1k_kertas', label: 'Kertas 1 Ribu', speech: 'Seribu Rupiah' },
  { id: '1k_logam', label: 'Logam 1 Ribu', speech: 'Seribu Rupiah' },
  { id: '500_logam', label: 'Logam 500', speech: 'Lima Ratus Rupiah' },
  { id: '200_logam', label: 'Logam 200', speech: 'Dua Ratus Rupiah' },
  { id: '100_logam', label: 'Logam 100', speech: 'Seratus Rupiah' }
];

function App() {
  const webcamRef = useRef(null);
  const [mode, setMode] = useState('predict'); // 'predict' | 'train'
  const [facingMode, setFacingMode] = useState('environment'); // 'environment' (belakang) | 'user' (depan)
  const [engine, setEngine] = useState('local'); // 'local' | 'cloud'
  // API Key TIDAK BOLEH ditaruh di sini agar bisa di-push ke GitHub.
  // Silakan masukkan API Key melalui tombol Pengaturan (⚙️) di aplikasi.
  const [apiKey, setApiKey] = useState(localStorage.getItem('gemini_api_key') || '');
  const [showApiModal, setShowApiModal] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false);
  const [lastResult, setLastResult] = useState(null);
  const [error, setError] = useState(null);
  const [hasCamera, setHasCamera] = useState(true);
  
  // AI Models
  const [net, setNet] = useState(null);
  const [classifier, setClassifier] = useState(null);
  const [isModelLoading, setIsModelLoading] = useState(true);
  const [trainingCounts, setTrainingCounts] = useState({});
  const [cvReady, setCvReady] = useState(false);
  const [sensorBox, setSensorBox] = useState(null);
  const sensorBoxRef = useRef(null);
  const requestRef = useRef();

  useEffect(() => {
    window.speechSynthesis.getVoices(); // Init voices
    initModels();

    // Tunggu OpenCV dimuat
    const checkCv = setInterval(() => {
      if (window.cv && window.cv.Mat) {
        clearInterval(checkCv);
        setCvReady(true);
        console.log("OpenCV siap untuk pelacakan objek!");
      }
    }, 500);
    return () => clearInterval(checkCv);
  }, []);

  const getSerializedDataset = (classifierObj) => {
    const dataset = classifierObj.getClassifierDataset();
    const datasetObj = {};
    Object.keys(dataset).forEach(key => {
      // Jangan simpan background agar model bisa beradaptasi di device/ruangan lain
      if (key !== 'none_background') {
        const data = dataset[key].dataSync();
        datasetObj[key] = {
          data: Array.from(data),
          shape: dataset[key].shape
        };
      }
    });
    return JSON.stringify(datasetObj);
  };

  const loadFromJSON = (jsonStr, classifierInstance) => {
    try {
      const datasetObj = JSON.parse(jsonStr);
      if (Object.keys(datasetObj).length === 0) return false;
      const tensorObj = {};
      const counts = {};
      
      const existingDataset = classifierInstance.getClassifierDataset();
      if (existingDataset['none_background']) {
        tensorObj['none_background'] = existingDataset['none_background'];
      }

      Object.keys(datasetObj).forEach(key => {
        tensorObj[key] = tf.tensor2d(datasetObj[key].data, datasetObj[key].shape);
        counts[key] = datasetObj[key].shape[0];
      });
      classifierInstance.setClassifierDataset(tensorObj);
      setTrainingCounts(prev => ({...prev, ...counts}));
      return true;
    } catch (e) {
      console.error("Failed to load model", e);
      return false;
    }
  };

  const initModels = async () => {
    setIsModelLoading(true);
    try {
      await tf.ready();
      console.log('TensorFlow.js is ready');
      const loadedNet = await mobilenet.load();
      const loadedClassifier = knnClassifier.create();
      
      // Load dari LocalStorage jika ada
      const savedModel = localStorage.getItem('moneyClassifier');
      if (savedModel) {
        loadFromJSON(savedModel, loadedClassifier);
        console.log("Model berhasil dimuat dari LocalStorage");
      }

      setNet(loadedNet);
      setClassifier(loadedClassifier);
      console.log('Models loaded successfully');
    } catch (err) {
      console.error(err);
      setError("Gagal memuat model AI. Pastikan koneksi internet stabil saat pertama kali membuka.");
    } finally {
      setIsModelLoading(false);
    }
  };

  // Auto-save ke LocalStorage setiap ada perubahan jumlah training
  useEffect(() => {
    if (classifier && Object.keys(trainingCounts).length > 0) {
      const jsonStr = getSerializedDataset(classifier);
      localStorage.setItem('moneyClassifier', jsonStr);
    }
  }, [trainingCounts, classifier]);

  const exportModel = () => {
    if (!classifier) return;
    const jsonStr = getSerializedDataset(classifier);
    const blob = new Blob([jsonStr], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'model_uang_tunanetra.json';
    a.click();
    URL.revokeObjectURL(url);
  };

  const importModel = (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (event) => {
      const success = loadFromJSON(event.target.result, classifier);
      if (success) {
        localStorage.setItem('moneyClassifier', event.target.result);
        alert("Model berhasil dimuat!");
      } else {
        alert("Gagal memuat model. Format file salah.");
      }
    };
    reader.readAsText(file);
    e.target.value = ''; // Reset input
  };

  const resetModel = () => {
    if (window.confirm("Yakin ingin menghapus memori AI? Semua uang yang sudah dilatih akan hilang dan Anda harus mengajarinya dari awal.")) {
      if (classifier) {
        classifier.clearAllClasses();
      }
      setTrainingCounts({});
      localStorage.removeItem('moneyClassifier');
      hasAutoCalibrated.current = false;
      alert("Memori AI berhasil dikosongkan!");
    }
  };

  const speak = (text) => {
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = 'id-ID';
    utterance.rate = 1.0;
    window.speechSynthesis.speak(utterance);
  };


  const audioCtxRef = useRef(null);
  const hasAutoCalibrated = useRef(false);

  const initAudio = () => {
    if (!audioCtxRef.current) {
      audioCtxRef.current = new (window.AudioContext || window.webkitAudioContext)();
    }
    if (audioCtxRef.current.state === 'suspended') {
      audioCtxRef.current.resume();
    }
  };

  // Fungsi untuk memotong gambar kamera tepat di posisi sensor kotak dan ZOOM ke ukuran objek
  const getTargetImageTensor = () => {
    const video = webcamRef.current.video;
    const canvas = document.createElement('canvas');
    canvas.width = 280;
    canvas.height = 280;
    const ctx = canvas.getContext('2d');
    
    const currentBox = sensorBoxRef.current;
    
    if (!currentBox) {
      // Jika belum melacak, crop tengah default
      const size = Math.min(video.videoWidth, video.videoHeight);
      const startX = (video.videoWidth - size) / 2;
      const startY = (video.videoHeight - size) / 2;
      ctx.drawImage(video, startX, startY, size, size, 0, 0, 280, 280);
    } else {
      // Hitung koordinat crop berdasarkan posisi sensorBox
      const winW = window.innerWidth;
      const winH = window.innerHeight;
      const vw = video.videoWidth;
      const vh = video.videoHeight;
      
      const vRatio = vw / vh;
      const wRatio = winW / winH;
      let drawScale, xOffset = 0, yOffset = 0;
      if (wRatio > vRatio) {
        drawScale = winW / vw;
        yOffset = (winH - (vh * drawScale)) / 2;
      } else {
        drawScale = winH / vh;
        xOffset = (winW - (vw * drawScale)) / 2;
      }
      
      const videoCx = (currentBox.cx - xOffset) / drawScale;
      const videoCy = (currentBox.cy - yOffset) / drawScale;
      
      // Ambil dimensi kotak pelacak, jadikan persegi dengan margin 40% agar koin tidak terpotong
      const maxDim = Math.max(currentBox.w, currentBox.h) * 1.4;
      const cropSize = maxDim / drawScale; 
      
      const startX = videoCx - cropSize / 2;
      const startY = videoCy - cropSize / 2;
      
      // AJAIB: Ini akan menarik koin kecil dan men-ZOOM penuh ke layar 280x280 untuk AI!
      ctx.drawImage(video, startX, startY, cropSize, cropSize, 0, 0, 280, 280);
    }
    return tf.browser.fromPixels(canvas);
  };

  // AJAIB: Data Augmentation
  // Daripada hanya mengambil 1 gambar, sistem akan mengambil 7 variasi gambar sekaligus
  // (diterangkan, digelapkan, di-zoom, digeser) agar AI 100% kebal terhadap perubahan kondisi!
  const getAugmentedTensors = () => {
    const video = webcamRef.current.video;
    const tensors = [];
    
    let baseVideoCx, baseVideoCy, baseCropSize, drawScale;
    
    const currentBox = sensorBoxRef.current;
    
    if (!currentBox) {
      const size = Math.min(video.videoWidth, video.videoHeight);
      baseVideoCx = video.videoWidth / 2;
      baseVideoCy = video.videoHeight / 2;
      baseCropSize = size;
      drawScale = 1;
    } else {
      const winW = window.innerWidth;
      const winH = window.innerHeight;
      const vw = video.videoWidth;
      const vh = video.videoHeight;
      const vRatio = vw / vh;
      const wRatio = winW / winH;
      let xOffset = 0, yOffset = 0;
      if (wRatio > vRatio) {
        drawScale = winW / vw;
        yOffset = (winH - (vh * drawScale)) / 2;
      } else {
        drawScale = winH / vh;
        xOffset = (winW - (vw * drawScale)) / 2;
      }
      baseVideoCx = (currentBox.cx - xOffset) / drawScale;
      baseVideoCy = (currentBox.cy - yOffset) / drawScale;
      const maxDim = Math.max(currentBox.w, currentBox.h) * 1.4;
      baseCropSize = maxDim / drawScale; 
    }

    const variations = [
      { scale: 1.0, dx: 0, dy: 0, filter: 'none' }, // Asli
      { scale: 1.15, dx: 0, dy: 0, filter: 'none' }, // Zoom in
      { scale: 0.85, dx: 0, dy: 0, filter: 'none' }, // Zoom out
      { scale: 1.0, dx: 15, dy: 15, filter: 'none' }, // Geser
      { scale: 1.0, dx: -15, dy: -15, filter: 'none' }, // Geser
      { scale: 1.0, dx: 0, dy: 0, filter: 'brightness(1.3)' }, // Lebih Terang
      { scale: 1.0, dx: 0, dy: 0, filter: 'contrast(1.3)' } // Lebih Kontras
    ];
    
    variations.forEach(v => {
      const canvas = document.createElement('canvas');
      canvas.width = 280;
      canvas.height = 280;
      const ctx = canvas.getContext('2d');
      ctx.filter = v.filter;
      
      const vCropSize = baseCropSize * v.scale;
      const vCx = baseVideoCx + (v.dx / drawScale);
      const vCy = baseVideoCy + (v.dy / drawScale);
      
      const startX = vCx - vCropSize / 2;
      const startY = vCy - vCropSize / 2;
      
      ctx.drawImage(video, startX, startY, vCropSize, vCropSize, 0, 0, 280, 280);
      tensors.push(tf.browser.fromPixels(canvas));
    });
    
    return tensors;
  };

  // Auto-calibrasi latar belakang diam-diam agar AI tahu seperti apa ruangan tanpa uang
  useEffect(() => {
    if (!isModelLoading && net && classifier && webcamRef.current && mode === 'predict' && !hasAutoCalibrated.current) {
      setTimeout(async () => {
        try {
          const video = webcamRef.current?.video;
          if (video && video.readyState === 4) {
            for (let i = 0; i < 5; i++) {
              const img = getTargetImageTensor();
              const features = net.infer(img, true);
              classifier.addExample(features, 'none_background');
              img.dispose();
              await new Promise(r => setTimeout(r, 200));
            }
            hasAutoCalibrated.current = true;
            console.log("Latar belakang berhasil dikalibrasi otomatis");
          }
        } catch (e) {
          console.error("Auto-kalibrasi gagal", e);
        }
      }, 2000);
    }
  }, [isModelLoading, net, classifier, mode]);

  // Pelacakan Objek menggunakan OpenCV
  const trackObject = useCallback(() => {
    if (!window.cv || !webcamRef.current?.video || webcamRef.current.video.readyState !== 4) {
      requestRef.current = requestAnimationFrame(trackObject);
      return;
    }

    const video = webcamRef.current.video;
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    
    const canvas = document.createElement('canvas');
    const scale = 0.25; 
    canvas.width = vw * scale;
    canvas.height = vh * scale;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    
    try {
      let src = window.cv.imread(canvas);
      let gray = new window.cv.Mat();
      let blurred = new window.cv.Mat();
      let edges = new window.cv.Mat();
      
      window.cv.cvtColor(src, gray, window.cv.COLOR_RGBA2GRAY);
      window.cv.GaussianBlur(gray, blurred, new window.cv.Size(5, 5), 0);
      window.cv.Canny(blurred, edges, 30, 100); // Threshold lebih rendah untuk koin
      
      // Kernel lebih kecil agar koin tidak menyatu dengan objek lain di dekatnya
      let M = window.cv.Mat.ones(7, 7, window.cv.CV_8U);
      window.cv.dilate(edges, edges, M, new window.cv.Point(-1, -1), 2);
      M.delete();
      
      let contours = new window.cv.MatVector();
      let hierarchy = new window.cv.Mat();
      window.cv.findContours(edges, contours, hierarchy, window.cv.RETR_EXTERNAL, window.cv.CHAIN_APPROX_SIMPLE);
      
      let bestScore = -1;
      let maxRect = null;
      
      const centerX = canvas.width / 2;
      const centerY = canvas.height / 2;
      
      for (let i = 0; i < contours.size(); ++i) {
        let cnt = contours.get(i);
        let area = window.cv.contourArea(cnt);
        
        if (area > 20) { // Threshold sangat rendah untuk mendeteksi koin kecil
          let rect = window.cv.boundingRect(cnt);
          let rectCx = rect.x + rect.width / 2;
          let rectCy = rect.y + rect.height / 2;
          
          // Hitung jarak objek dari tengah layar
          let dx = rectCx - centerX;
          let dy = rectCy - centerY;
          let dist = Math.sqrt(dx*dx + dy*dy);
          
          // Objek di tengah akan mendapat skor jauh lebih tinggi daripada objek besar di pinggir
          let score = area / (dist + 5); 
          
          if (score > bestScore) {
            bestScore = score;
            maxRect = rect;
          }
        }
        cnt.delete();
      }
      
      if (maxRect) { 
        const origX = maxRect.x / scale;
        const origY = maxRect.y / scale;
        const origW = maxRect.width / scale;
        const origH = maxRect.height / scale;
        
        const winW = window.innerWidth;
        const winH = window.innerHeight;
        
        const vRatio = vw / vh;
        const wRatio = winW / winH;
        let drawScale, xOffset = 0, yOffset = 0;
        if (wRatio > vRatio) {
          drawScale = winW / vw;
          yOffset = (winH - (vh * drawScale)) / 2;
        } else {
          drawScale = winH / vh;
          xOffset = (winW - (vw * drawScale)) / 2;
        }
        
        const finalX = (origX * drawScale) + xOffset;
        const finalY = (origY * drawScale) + yOffset;
        let finalW = origW * drawScale;
        let finalH = origH * drawScale;
        
        finalW = Math.max(80, Math.min(finalW, 400));
        finalH = Math.max(80, Math.min(finalH, 400));
        
        const cx = finalX + finalW/2;
        const cy = finalY + finalH/2;
        
        setSensorBox(prev => {
          const next = { cx, cy, w: finalW, h: finalH };
          if (!prev) {
            sensorBoxRef.current = next;
            return next;
          }
          const smoothed = {
            cx: prev.cx * 0.85 + cx * 0.15, 
            cy: prev.cy * 0.85 + cy * 0.15,
            w: prev.w * 0.85 + finalW * 0.15, 
            h: prev.h * 0.85 + finalH * 0.15
          };
          sensorBoxRef.current = smoothed;
          return smoothed;
        });
      } else {
        // Jika tidak ada objek, pelan-pelan kembali ke tengah dan kembali ke ukuran normal
        setSensorBox(prev => {
          if (!prev) return null;
          const winW = window.innerWidth;
          const winH = window.innerHeight;
          const smoothed = {
            cx: prev.cx * 0.95 + (winW / 2) * 0.05,
            cy: prev.cy * 0.95 + (winH / 2) * 0.05,
            w: prev.w * 0.95 + 280 * 0.05,
            h: prev.h * 0.95 + 280 * 0.05
          };
          sensorBoxRef.current = smoothed;
          return smoothed;
        });
      }
      
      src.delete(); gray.delete(); blurred.delete(); edges.delete();
      contours.delete(); hierarchy.delete();
    } catch (e) {
       console.error("CV Error", e);
    }
    
    requestRef.current = requestAnimationFrame(trackObject);
  }, []);

  useEffect(() => {
    if (cvReady) {
      requestRef.current = requestAnimationFrame(trackObject);
    }
    return () => cancelAnimationFrame(requestRef.current);
  }, [cvReady, trackObject]);

  const playSound = (type) => {
    try {
      initAudio();
      const audioCtx = audioCtxRef.current;
      const oscillator = audioCtx.createOscillator();
      const gainNode = audioCtx.createGain();
      
      oscillator.connect(gainNode);
      gainNode.connect(audioCtx.destination);
      
      if (type === 'scan') {
        oscillator.type = 'sine';
        oscillator.frequency.setValueAtTime(880, audioCtx.currentTime); // A5
        gainNode.gain.setValueAtTime(0.1, audioCtx.currentTime);
        oscillator.start();
        oscillator.stop(audioCtx.currentTime + 0.1);
      } else if (type === 'success') {
        oscillator.type = 'triangle';
        oscillator.frequency.setValueAtTime(523.25, audioCtx.currentTime); // C5
        oscillator.frequency.exponentialRampToValueAtTime(1046.50, audioCtx.currentTime + 0.15); // C6
        gainNode.gain.setValueAtTime(0.2, audioCtx.currentTime);
        oscillator.start();
        oscillator.stop(audioCtx.currentTime + 0.2);
      } else if (type === 'error') {
        oscillator.type = 'square';
        oscillator.frequency.setValueAtTime(200, audioCtx.currentTime);
        gainNode.gain.setValueAtTime(0.05, audioCtx.currentTime);
        oscillator.start();
        oscillator.stop(audioCtx.currentTime + 0.2);
      }
    } catch (e) {
      console.error("Audio API not supported");
    }
  };

  // ----- TRAINING LOGIC -----
  const addExample = useCallback(async (classId) => {
    if (!net || !classifier || !webcamRef.current) return;
    
    if (navigator.vibrate) navigator.vibrate(50);

    const video = webcamRef.current.video;
    if (video.readyState !== 4) return;

    // Ambil 7 variasi gambar sekaligus (Data Augmentation)
    const imgTensors = getAugmentedTensors();
    
    imgTensors.forEach(img => {
      const features = net.infer(img, true);
      classifier.addExample(features, classId);
      img.dispose();
    });
    
    setTrainingCounts(prev => ({
      ...prev,
      [classId]: (prev[classId] || 0) + 1
    }));
  }, [net, classifier, sensorBox]);


  // ----- PREDICTION LOGIC -----
  const captureAndPredict = useCallback(async () => {
    if (mode !== 'predict' || isProcessing || isModelLoading) return;
    initAudio(); 
    
    setError(null);
    setIsProcessing(true);
    if (navigator.vibrate) navigator.vibrate(50);
    playSound('scan'); 

    try {
      const video = webcamRef.current.video;
      if (video.readyState !== 4) throw new Error("Kamera belum siap");

      if (engine === 'local') {
        // MODE LOKAL (Sepenuhnya Offline)
        const counts = classifier.getClassExampleCount();
        const hasTrainedMoney = Object.keys(counts).some(k => k !== 'none_background');
  
        if (!hasTrainedMoney) {
          playSound('error');
          speak("Model lokal belum dilatih uang. Silakan masuk ke mode latih manual.");
          setIsProcessing(false);
          return;
        }

        const img = getTargetImageTensor();
        const features = net.infer(img, true);
        const result = await classifier.predictClass(features, 5);
        img.dispose();

        if (result.label === 'none_background' || result.confidences[result.label] < 0.85) {
          setLastResult("Tidak ada uang");
          playSound('error');
          speak("Tidak ada uang terdeteksi atau gambar kurang jelas.");
        } else {
          const found = CLASSES.find(c => c.id === result.label);
          if (found) {
            setLastResult(found.label + " (Mode Lokal)");
            speak(found.speech);
            playSound('success');
          }
        }
      } else {
        // MODE CLOUD (Otomatis + API + Belajar Sendiri)
        if (!apiKey) {
          setShowApiModal(true);
          setIsProcessing(false);
          return;
        }

        const img = getTargetImageTensor();
        const features = net.infer(img, true);
        
        let localResult = null;
        let localConfidence = 0;

        // 1. Cek ingatan Lokal terlebih dahulu (Hemat Kuota & Sangat Cepat)
        const counts = classifier.getClassExampleCount();
        if (Object.keys(counts).length > 0) {
          try {
            const res = await classifier.predictClass(features, 5);
            localResult = res.label;
            localConfidence = res.confidences[res.label];
          } catch(e) { console.error(e); }
        }

        if (localResult && localConfidence >= 0.85) {
          if (localResult === 'none_background') {
            setLastResult("Tidak ada uang");
            playSound('error');
            speak("Tidak ada uang terdeteksi atau gambar kurang jelas.");
            img.dispose();
            setIsProcessing(false);
            return;
          } else {
            const found = CLASSES.find(c => c.id === localResult);
            if (found) {
              setLastResult(found.label + " (Mode Cloud Cepat)");
              speak(found.speech);
              playSound('success');
              img.dispose();
              setIsProcessing(false);
              return;
            }
          }
        }
        
        // 2. Jika lokal ragu atau belum belajar, gunakan API Cloud
        const base64Img = webcamRef.current.getScreenshot();
        if (!base64Img) throw new Error("Gagal mengambil gambar");
        const base64Data = base64Img.split(',')[1];
        
        const idList = CLASSES.map(c => c.id).join(", ");
        
        const res = await fetch(`https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key=${apiKey}`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            contents: [{
              parts: [
                { text: `Anda adalah mesin klasifikasi uang Rupiah. Analisis gambar uang ini. Balas HANYA dengan salah satu ID pasti berikut: [${idList}]. Jika gambar kabur, bukan uang, atau tidak jelas, balas HANYA dengan: none_background.` },
                { inline_data: { mime_type: "image/jpeg", data: base64Data } }
              ]
            }],
            generationConfig: { temperature: 0.1 }
          })
        });
        
        if (!res.ok) throw new Error("API Key tidak valid atau kuota habis");
        
        const data = await res.json();
        const textResponse = data.candidates[0].content.parts[0].text.trim();
        
        if (textResponse === 'none_background' || !CLASSES.find(c => c.id === textResponse)) {
          setLastResult("Tidak ada uang");
          playSound('error');
          speak("Tidak ada uang terdeteksi atau gambar kurang jelas.");
        } else {
          const found = CLASSES.find(c => c.id === textResponse);
          if (found) {
            setLastResult(found.label + " (Mode Cloud API)");
            speak(found.speech);
            playSound('success');

            // AJAIB: AUTO-LABELING! AI Lokal langsung menyalin kepintaran AI Cloud!
            const augmentedTensors = getAugmentedTensors();
            augmentedTensors.forEach(augImg => {
              const augFeat = net.infer(augImg, true);
              classifier.addExample(augFeat, found.id);
              augImg.dispose();
            });
            
            setTrainingCounts(prev => ({ ...prev, [found.id]: (prev[found.id] || 0) + 7 }));
          }
        }
        img.dispose();
      }
    } catch (err) {
      console.error(err);
      setError("Gagal mendeteksi: " + err.message);
      playSound('error');
    } finally {
      setIsProcessing(false);
    }
  }, [mode, isProcessing, isModelLoading, net, classifier, apiKey, engine]);

  const [isAutoTraining, setIsAutoTraining] = useState(false);

  const startAutoTrain = async (classId, className) => {
    if (isAutoTraining) return;
    setIsAutoTraining(true);
    
    speak(`Mulai mempelajari ${className}. Tolong putar dan bolak-balikkan uang perlahan di depan kamera.`);
    
    await new Promise(r => setTimeout(r, 3000));
    
    for (let i = 0; i < 10; i++) {
      if (navigator.vibrate) navigator.vibrate(50);
      playSound('scan');
      
      await addExample(classId); 
      await new Promise(r => setTimeout(r, 400)); 
    }
    
    speak(`Selesai mempelajari ${className}. Silakan latih uang lainnya.`);
    setIsAutoTraining(false);
  };

  const saveApiKey = (key) => {
    setApiKey(key);
    localStorage.setItem('gemini_api_key', key);
    setShowApiModal(false);
    alert("API Key berhasil disimpan! Anda sekarang menggunakan AI Cloud super pintar.");
  };

  return (
    <div className={`app-container ${mode === 'predict' ? 'predict-mode' : 'train-mode'}`}>
      {/* Background Camera */}
      <div className="webcam-wrapper">
        <Webcam
          audio={false}
          ref={webcamRef}
          screenshotFormat="image/jpeg"
          videoConstraints={{ facingMode: facingMode }}
          mirrored={facingMode === 'user'}
          onUserMediaError={() => setHasCamera(false)}
          className="webcam"
        />
      </div>

      {/* Sensor Visuals */}
      <div className="sensor-frame" style={{
        left: sensorBox ? `${sensorBox.cx}px` : '50%',
        top: sensorBox ? `${sensorBox.cy}px` : '50%',
        width: sensorBox ? `${Math.max(sensorBox.w, sensorBox.h) * 1.4}px` : '280px',
        height: sensorBox ? `${Math.max(sensorBox.w, sensorBox.h) * 1.4}px` : '280px',
        transform: 'translate(-50%, -50%)',
      }}>
        <div className="corner-tr"></div>
        <div className="corner-bl"></div>
        <div className="scan-line"></div>
      </div>

      {/* Main Prediction UI */}
      {mode === 'predict' && (
        <div className="ui-overlay predict-ui" onClick={captureAndPredict}>
          <div style={{ position: 'absolute', top: '1rem', left: '1rem', display: 'flex', gap: '0.5rem', zIndex: 10 }}>
            <button 
              className="mode-toggle-btn" 
              style={{ position: 'static' }}
              onClick={(e) => { e.stopPropagation(); setFacingMode(prev => prev === 'environment' ? 'user' : 'environment'); }}
            >
              <RefreshCcw size={18} /> Balik
            </button>
            <button 
              className="mode-toggle-btn" 
              style={{ position: 'static', backgroundColor: engine === 'cloud' ? '#8b5cf6' : '#334155' }}
              onClick={(e) => { 
                e.stopPropagation(); 
                setEngine(prev => prev === 'local' ? 'cloud' : 'local');
                if (engine === 'local' && !apiKey) setShowApiModal(true);
              }}
            >
              {engine === 'cloud' ? '☁️ Mode Cloud' : '📱 Mode Lokal'}
            </button>
            <button 
              className="mode-toggle-btn" 
              style={{ position: 'static', backgroundColor: 'transparent', padding: '0.5rem' }}
              onClick={(e) => { e.stopPropagation(); setShowApiModal(true); }}
            >
              ⚙️
            </button>
          </div>

          <button 
            className="mode-toggle-btn" 
            onClick={(e) => { e.stopPropagation(); setMode('train'); }}
          >
            <Settings size={24} /> Latih Manual
          </button>
          
          <div className="status-area">
            {isModelLoading ? (
              <div className="loading-state">
                <Loader2 className="spinner" size={48} />
                <p>Memanaskan Mesin AI...</p>
              </div>
            ) : isProcessing ? (
              <div className="loading-state">
                <Loader2 className="spinner" size={48} />
                <p>Menganalisis...</p>
              </div>
            ) : lastResult ? (
              <div className="result-state">
                <h2 style={{fontSize: '2rem'}}>{lastResult}</h2>
                <p>Ketuk layar untuk memindai lagi</p>
              </div>
            ) : (
              <div className="idle-state">
                <Camera size={64} className="pulse-icon" />
                <h2>Ketuk Layar Untuk Memindai</h2>
                <p>AI akan otomatis menyeimbangkan kuota dan memori lokal</p>
              </div>
            )}
          </div>
        </div>
      )}

      {/* API Key Modal */}
      {showApiModal && (
        <div className="modal-overlay" style={{
          position: 'absolute', top: 0, left: 0, right: 0, bottom: 0, 
          backgroundColor: 'rgba(0,0,0,0.8)', zIndex: 100,
          display: 'flex', justifyContent: 'center', alignItems: 'center'
        }}>
          <div className="modal-content" style={{
            background: '#1e293b', padding: '2rem', borderRadius: '16px', maxWidth: '400px', width: '90%'
          }}>
            <h2 style={{marginBottom: '1rem'}}>Aktivasi AI Cloud</h2>
            <p style={{marginBottom: '1rem', color: '#94a3b8', fontSize: '0.9rem'}}>
              Untuk menggunakan pendeteksi otomatis tanpa pelatihan, masukkan Gemini API Key gratis Anda. Anda bisa mendapatkannya di <b>aistudio.google.com</b>.
            </p>
            <input 
              type="text" 
              placeholder="Masukkan API Key (AIzaSy...)" 
              style={{ width: '100%', padding: '0.75rem', borderRadius: '8px', border: '1px solid #475569', background: '#0f172a', color: 'white', marginBottom: '1rem' }}
              onKeyDown={(e) => {
                if (e.key === 'Enter') saveApiKey(e.target.value);
              }}
              onBlur={(e) => saveApiKey(e.target.value)}
            />
            <div style={{display: 'flex', gap: '1rem', justifyContent: 'flex-end'}}>
              <button 
                onClick={() => { setShowApiModal(false); setEngine('local'); }}
                style={{ padding: '0.5rem 1rem', background: 'transparent', color: 'white', border: 'none', cursor: 'pointer' }}
              >Batal</button>
            </div>
          </div>
        </div>
      )}

      {/* Training UI */}
      {mode === 'train' && (
        <div className="ui-overlay train-ui">
          <header className="train-header">
            <div>
              <h2>Mode Pelatihan AI</h2>
              <p>Tekan tombol "Pelajari Otomatis" dan biarkan sistem memotret uang Anda secara mandiri.</p>
              <div style={{display: 'flex', gap: '0.5rem', marginTop: '1rem', flexWrap: 'wrap'}}>
                <button className="mode-toggle-btn" style={{position:'static', padding: '0.5rem'}} onClick={exportModel}>
                  <Download size={16}/> Simpan
                </button>
                <label className="mode-toggle-btn" style={{position:'static', padding: '0.5rem', cursor: 'pointer'}}>
                  <Upload size={16}/> Muat
                  <input type="file" accept=".json" style={{display: 'none'}} onChange={importModel} />
                </label>
                <button className="mode-toggle-btn" style={{position:'static', padding: '0.5rem', backgroundColor: '#ef4444', color: 'white', border: 'none'}} onClick={resetModel}>
                  <Trash2 size={16}/> Reset AI
                </button>
              </div>
            </div>
            <button className="close-btn" onClick={() => setMode('predict')}>
              <X size={32} /> Tutup
            </button>
          </header>

          <div className="train-classes-container">
            {CLASSES.map(c => (
              <div key={c.id} className="train-class-card">
                <div className="class-info">
                  <h3>{c.label}</h3>
                  <span className="count-badge">{trainingCounts[c.id] || 0} contoh</span>
                </div>
                <button 
                  className="train-btn"
                  onClick={() => startAutoTrain(c.id, c.speech)}
                  disabled={isAutoTraining}
                  style={{ opacity: isAutoTraining ? 0.5 : 1 }}
                >
                  <Plus size={24} /> Pelajari Otomatis
                </button>
              </div>
            ))}
          </div>
        </div>
      )}

      {error && (
        <div className="toast-error">
          {error}
        </div>
      )}
    </div>
  );
}

export default App;
