import os
from dotenv import load_dotenv
from flask import Flask, render_template, request, jsonify
from calculator import calculate_distribution

load_dotenv()

app = Flask(__name__)


def generate_gemini_studi_kasus(calc_result: dict, action: str = "jawaban_lalu_soal", question: str = "") -> dict:
    """Integrasi langsung Gemini API menggunakan GEMINI_API_KEY dari file .env (tanpa ai_service.py)."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
    meta = calc_result["meta"]
    s = calc_result["summary"]
    p = calc_result["params"]

    prompts = {
        "jawaban_lalu_soal": (
            "Susun output dengan urutan ketat dalam Bahasa Indonesia: "
            "1) JAWABAN & HASIL HITUNG dulu (jelaskan nilai PMF/PDF, CDF, mean teori vs simulasi), "
            "2) RANGKUMAN singkat hasil perhitungan & konvergensi simulasi, "
            "3) SOAL STUDI KASUS realistis yang dirangkum dari hasil generate distribusi tersebut (sertakan kunci jawaban di bagian akhir)."
        ),
        "rangkum_soal": "Rangkum hasil generate distribusi ini menjadi 1 soal studi kasus yang menarik dan jelas tanpa membocorkan jawaban di awal.",
        "simulasi_vs_teori": "Bandingkan mean dan varians simulasi berjalan dengan nilai teoretis SciPy secara ringkas.",
        "soal_pembahasan": "Buat 1 soal studi kasus lengkap dari hasil distribusi ini beserta langkah penyelesaian step-by-step dan jawaban akhir.",
        "chat": f"Jawab pertanyaan ini berdasarkan hasil generate distribusi & simulasi (beri jawaban dulu lalu ringkas): {question}",
    }
    instruction = prompts.get(action, prompts["jawaban_lalu_soal"])

    if not api_key or api_key == "your_gemini_api_key_here":
        return {
            "source": "env-belum-diisi",
            "content": (
                "GEMINI_API_KEY belum diisi di file .env.\n\n"
                "Silakan buka file .env di folder proyek, lalu isi:\n"
                "GEMINI_API_KEY=AIzaSy...\n\n"
                "Setelah itu simpan dan restart `python app.py` agar Gemini langsung "
                "mengubah hasil generate distribusi menjadi soal studi kasus."
            ),
        }

    from google import genai
    client = genai.Client(api_key=api_key)
    prompt = (
        f"Data hasil generate distribusi:\n"
        f"- Distribusi: {meta['name']} ({meta['category']})\n"
        f"- Parameter: {p}\n"
        f"- {meta['label_y']}: {s['point_prob']}\n"
        f"- CDF P(X <= x): {s['cdf']} ({s['cdf']*100:.2f}%)\n"
        f"- Mean teori: {s['mean']}, Varians: {s['variance']}\n"
        f"- Mean simulasi ({s['sim_n']} sampel): {s['sim_mean']}\n\n"
        f"Tugas:\n{instruction}"
    )
    resp = client.models.generate_content(model=model_name, contents=prompt)
    return {"source": model_name, "content": resp.text}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/calculate", methods=["POST"])
def api_calculate():
    try:
        payload = request.get_json(force=True) or {}
        data = calculate_distribution(
            payload.get("dist_type", "hypergeometric"),
            payload.get("params", {}),
            payload.get("sim_n", 1000),
            payload.get("seed", 42),
        )
        return jsonify({"ok": True, "data": data})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 400


@app.route("/api/ai-assistant", methods=["POST"])
def api_ai_assistant():
    try:
        payload = request.get_json(force=True) or {}
        calc_result = payload.get("calc_result") or calculate_distribution(
            payload.get("dist_type", "hypergeometric"),
            payload.get("params", {}),
            payload.get("sim_n", 1000),
            payload.get("seed", 42),
        )
        ai_res = generate_gemini_studi_kasus(
            calc_result,
            action=payload.get("action", "jawaban_lalu_soal"),
            question=payload.get("question", ""),
        )
        return jsonify({"ok": True, "ai": ai_res})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 5000)), debug=True)
