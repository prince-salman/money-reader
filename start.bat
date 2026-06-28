@echo off
echo Menjalankan Prototipe Frontend...
cd frontend
start cmd /k "title Frontend Web && npm run dev"

echo.
echo Aplikasi sedang berjalan!
echo Silakan buka http://localhost:5173 di browser Anda.
pause
