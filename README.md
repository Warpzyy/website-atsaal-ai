# ATSAAL NAJWAN — Probabilitas Lab (Direct Gemini API via .env)

## Perubahan Utama
- **Tanpa `ai_service.py`**: Integrasi Gemini API langsung di `app.py` menggunakan `GEMINI_API_KEY` dari file `.env`.
- Dari hasil generate distribusi (PMF/PDF, CDF, mean teori & simulasi), Gemini otomatis menyusunnya menjadi **soal studi kasus** sesuai alur *Jawaban Dulu → Rangkum Jadi Soal*.

## Cara Menjalankan
1. Buka file `.env` dan isi API Key Gemini kamu:
   ```env
   GEMINI_API_KEY=your_api_key_here
   GEMINI_MODEL=gemini-2.5-flash
   PORT=5000
   ```
2. Install dependensi:
   ```powershell
   pip install flask numpy scipy google-genai python-dotenv gunicorn
   ```
3. Jalankan server:
   ```powershell
   python app.py
   ```
4. Buka di laptop: `http://127.0.0.1:5000`
   Buka di HP (satu Wi-Fi/hotspot): `http://<IP-LAPTOP>:5000`
