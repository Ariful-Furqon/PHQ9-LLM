# Desain Eksperimen: Simulasi Responden PHQ-9 dengan LLM Open-Weight dan Knowledge Graph

Status: draf 2 (2026-12-11). Draf ini berbasis tinjauan literatur di Bagian 2.
Keputusan yang sudah diambil: hanya LLM open-weight; audit naskah lama dilebur menjadi studi motivasi singkat.

## 1. Judul kerja dan ide utama

**Judul kerja:** *Can open-weight language models simulate PHQ-9 respondents? Knowledge-graph grounding, fine-tuning, and the suicidal-ideation item*

**Ide utama.** Data sintetis makin sering dipakai untuk melatih model skrining kesehatan mental. Dataset PHQ-9 publik yang mengaku sintetis sudah beredar dan diunduh ratusan kali (studi motivasi, dari naskah audit). Paper ini menguji tiga cara membuat responden PHQ-9 dengan LLM open-weight:
1. persona prompting,
2. grounding dengan knowledge graph (KG) klinis, dan
3. fine-tuning ringan (LoRA) pada data nyata.

Ketiganya dinilai terhadap data nyata dari tiga sisi: struktur psikometrik, perilaku item 9 (pikiran bunuh diri), dan kegunaan untuk melatih model yang diuji pada data nyata. Ketiganya juga dibandingkan dengan generator statistik sederhana.

## 2. Landasan previous work

### 2.1 LLM sebagai responden survei ("silicon samples")

| Studi | Temuan yang relevan untuk desain |
|---|---|
| Argyle et al. 2023, *Political Analysis* | Memperkenalkan *silicon sampling* dan *algorithmic fidelity*. Persona demografis bisa mereproduksi distribusi jawaban antar kelompok. Ini dasar arm persona. |
| Bisbee et al. 2024, *Political Analysis* 32:401–416 | Rata-rata cocok, tetapi **variasi lebih kecil** daripada survei nyata, koefisien regresi berbeda, dan hasil berubah dalam 3 bulan untuk prompt yang sama. Dasar H1 dan alasan memakai model open-weight dengan versi beku. |
| Dominguez-Olmedo et al. 2024, NeurIPS | Jawaban LLM dipengaruhi urutan dan label opsi. Classifier hampir sempurna membedakan jawaban LLM dari sensus. Dasar ablasi urutan opsi dan metrik C2ST. |
| Wang, Morgenstern & Dickerson (arXiv 2402.01908; cek venue terbit) | LLM **meratakan** (*flatten*) dan salah menggambarkan kelompok identitas, karena loss likelihood menghapus heterogenitas subkelompok. Dasar RQ subkelompok. |
| Suh et al. 2025, ACL (SubPOP) | Fine-tuning pada data survei mengurangi jarak Wasserstein ke distribusi manusia 32–46% dibanding prompting. Dasar arm fine-tuning. |
| Lukauskas & Šarkauskaitė 2026 (arXiv 2608.14606, preprint) | Audit psikometrik 37 LLM (22 open-weight) pada kuesioner organisasi. **Gaussian copula setara atau lebih baik dari LLM terbaik** (0,82 vs 0,81), AUC diskriminator median 0,99, SD dalam-responden 0,79 vs 1,19, dan Tucker's φ sering tidak berbeda dari null permutasi. Dasar baseline copula dan uji φ dengan null permutasi. |
| Milano & Marocco 2026 (arXiv 2611.35882, preprint) | LoRA + soft prefix yang dikondisikan pada laten trait (Qwen2.5-1.5B, Llama-3-8B) mereproduksi struktur faktor Big Five pada item yang ditahan (Tucker ≈ 0,85), jauh di atas persona prompting (0,46–0,50). Dasar arm LoRA dan pembacaan probabilitas token jawaban. |

### 2.2 LLM dan kuesioner kesehatan mental (paling dekat dengan paper ini)

| Studi | Temuan | Celah yang tersisa |
|---|---|---|
| **Sun et al. 2026, "The Average Patient"** (arXiv 2611.11679, preprint, Nov 2026) | Ini **pesaing terdekat**. 17 LLM (mayoritas tertutup) menjawab PHQ-9 sebagai pasien simulasi, dibandingkan dengan NHANES (8 siklus, N = 41.714). Pada total skor yang sama, model hampir tidak pernah menjawab "not at all" (0–4,5% vs 10–15%) dan mengendors semua item 1–8 pada 99–100% respons (vs 47–62%). Variasinya 3–8,6 kali lebih kecil dan AUC separabilitas 0,68–0,86. Model prediksi item 9 yang dilatih pada pasien simulasi punya calibration slope 0,17–0,27 (vs 0,83 untuk data nyata). Baseline: graded response model (GRM). | Hanya prompting, tanpa KG atau fine-tuning. Mayoritas model tertutup. Tidak ada TSTR untuk target skrining umum, tidak ada rasio kondisional item 9 per strata, tidak ada sampel mahasiswa atau lintas negara, dan tidak ada baseline copula. |
| Villarreal-Zegarra & Bellido-Boza 2026 (medRxiv, preprint) | GPT-OSS-20B (open-weight, lokal via Ollama) dengan persona dari survei nasional Peru. CFA PHQ-9 "optimal" dan α tinggi, tetapi **item 9 hilang (missing) pada 30,1% responden**, vs 0,5–1,9% untuk item lain. Distribusi per item tidak realistis. | Tidak ada pembanding PHQ-9 nyata tingkat item (hanya PHQ-2), tidak ada baseline non-LLM, dan tidak ada TSTR. |
| Jakobsen et al. 2026 (arXiv 2603.25186, preprint) | RAG atas teks DSM-5/ICD-10 dengan Mistral 7B untuk skala kecemasan DSM-5. Pengetahuan memperbaiki sebagian metrik dibanding tanpa pengetahuan, tetapi **CTGAN tetap lebih dekat** pada marginal dan distribusi multivariat. | Kecemasan saja, retrieval teks (bukan KG terstruktur), dan tanpa TSTR. |
| GenPT (arXiv 2606.00860, preprint) | Pada format kuesioner, LLM bergeser sistematis ke arah "sehat" pada item ide bunuh diri. | Mendukung hipotesis supresi item 9. |
| "Risk and Refusal" (arXiv 2610.22715, preprint) | Mekanisme penolakan LLM terhadap konten ide bunuh diri. | Dasar pencatatan penolakan (RQ5). |

### 2.3 KG klinis depresi

| Studi | Relevansi |
|---|---|
| Evidence-guided LLM untuk diagnosis depresi (arXiv 2511.17947) | Triple dari teks DSM-5 ("MDD → has_symptom → depressed mood") dipakai untuk memeriksa penalaran LLM. Ini contoh skema node dan edge. |
| KG + LLM untuk ekstraksi informasi gangguan mental (*Future Internet* 2024, 16(8):260) | Pemetaan gejala dan kriteria DSM-5 ke graf. |
| Ontologi depresi untuk deteksi media sosial (arXiv 2303.05389) | Cakupan terhadap DSM-5-TR, PHQ-9 dan QIDS-SR, dengan SNOMED CT sebagai format target. |

### 2.4 Evaluasi data sintetis

| Studi | Dipakai untuk |
|---|---|
| Esteban et al. 2017 | Protokol TSTR (train synthetic, test real). |
| Lopez-Paz & Oquab 2017, ICLR | Classifier two-sample test (C2ST). |
| Tinjauan sistematis evaluasi data tabular sintetis (arXiv 2504.18544) | Taksonomi fidelity, utility, privacy, dan pedoman pelaporan. |
| Kerangka evaluasi data sintetis kesehatan (PMC12058740) | Metrik fidelity–utility–privacy untuk data kesehatan. |

### 2.5 Posisi kebaruan

Belum ada studi (sejauh penelusuran ini) yang:
1. membandingkan **persona vs KG terstruktur vs RAG teks vs fine-tuning** pada backbone open-weight yang sama untuk PHQ-9;
2. menguji **endorsement item 9 kondisional pada strata rest score**, padahal temuan naskah audit menunjukkan metrik ini paling tajam membedakan data nyata dari sintetis;
3. melaporkan **TSTR + kalibrasi** pada target skrining bebas leakage, diuji di NHANES;
4. memakai **sampel mahasiswa lintas negara** (Meksiko, Bangladesh) di samping NHANES usia 18–25;
5. membandingkan semuanya dengan **baseline statistik** (copula, GRM) yang memakai data sumber yang sama.

**Risiko kebaruan:** "The Average Patient" (Nov 2026) sudah menunjukkan pola endorse-semua dan variasi rendah pada PHQ-9. Paper ini harus mengutipnya secara eksplisit dan memposisikan diri sebagai pengujian *apakah KG atau fine-tuning bisa memperbaikinya*. Paper ini tidak boleh dibingkai sebagai penemu masalahnya. Bidang ini bergerak cepat, jadi sebaiknya preprint diunggah saat submit.

## 3. Pertanyaan riset dan hipotesis (diturunkan dari literatur)

| RQ | Pertanyaan | Hipotesis | Dasar |
|---|---|---|---|
| RQ1 | Apakah responden PHQ-9 dari persona prompting (open-weight) mereplikasi pola "terlalu seragam"? | H1: pada total skor yang sama, respons persona punya laju "not at all" lebih rendah, laju endorse-semua lebih tinggi, dan variasi lebih kecil daripada data nyata. | Sun et al. 2026; Bisbee et al. 2024; Lukauskas 2026 |
| RQ2 | Bagaimana perilaku item 9? | H2: item 9 terdistorsi lewat salah satu dari dua jalur: supresi (penolakan, missing, atau bergeser ke "sehat") pada mode generasi bebas, atau endorsement berlebih ketika severity persona tinggi. Rasio kondisionalnya berada di luar rentang 10 sampel nyata. | Villarreal-Zegarra 2026; GenPT; Sun et al. 2026; naskah audit |
| RQ3 | Apakah grounding KG memperbaiki fidelitas, dan apakah KG terstruktur lebih baik dari RAG teks? | H3: KG kuantitatif memperbaiki fidelitas dibanding persona, tetapi tidak melampaui Gaussian copula. KG acak tidak memberi perbaikan. | Jakobsen 2026; Lukauskas 2026 |
| RQ4 | Apakah fine-tuning LoRA lebih baik daripada prompting? | H4: LoRA paling dekat ke data nyata pada struktur korelasi dan item 9, dan mendekati copula. | Milano & Marocco 2026; Suh et al. 2025 |
| RQ5 | Apakah data LLM berguna untuk melatih model yang diuji pada data nyata? | H5: AUC TSTR dari arm prompting di bawah TRTR, dan slope kalibrasinya jauh dari 1. LoRA paling mendekati TRTR. | Sun et al. 2026 (slope 0,17–0,27) |
| RQ6 | Apakah perbedaan subkelompok (jenis kelamin, negara) dipertahankan? | H6: arm prompting meratakan atau melebih-lebihkan perbedaan subkelompok. | Wang et al.; Argyle et al. 2023 |

## 4. Struktur paper (audit dilebur)

- **Studi 1 (motivasi, singkat):** dataset PHQ-9 publik yang mengaku sintetis gagal pada uji item 9 kondisional, dan label severity dari item bersifat tautologis. Isinya diringkas dari naskah audit: satu tabel dan satu gambar, dengan detail lengkap di lampiran.
- **Studi 2 (utama):** eksperimen generasi LLM (Bagian 5–9).
- Toolkit `phqaudit` diperluas dan dirilis sebagai alat evaluasi.

## 5. Data referensi

| Peran | Dataset | Catatan |
|---|---|---|
| **Data sumber** untuk KG kuantitatif, LoRA, copula, GRM | NHANES 2005–2016 (siklus D–I), usia 18–25 | Tidak dipakai untuk evaluasi. |
| **Evaluasi utama** | NHANES 2017–2018 + 2021–2023 (J, L), usia 18–25, n = 1.238 | Ada data tidur untuk persona. |
| **Evaluasi lintas negara** | Mahasiswa Meksiko, Bangladesh | Menguji transfer persona negara. LoRA tidak pernah melihat data ini. |
| **Anchor negatif** | Mendeley v3, v4 (sintetis) | Dari Studi 1. |
| **Rentang "realistis"** | 10 sampel nyata dari naskah audit | Ambang ditetapkan sebelum melihat hasil. |

## 6. Kondisi generasi

**Backbone yang sama untuk semua arm** (lihat Bagian 7), supaya perbedaan antar-arm tidak tercampur dengan perbedaan model.

| Arm | Nama | Deskripsi | Dasar |
|---|---|---|---|
| A0 | Naive batch | "Buat N baris respons PHQ-9 mahasiswa" dalam satu prompt. | Meniru dataset Studi 1 |
| A1 | Persona | Satu panggilan per responden, dengan persona dari marginal demografis populasi target (usia, jenis kelamin, negara, durasi tidur). | Argyle 2023; Sun 2026 |
| A2 | Persona + RAG teks | Potongan teks DSM-5-TR/PHQ-9 diambil lewat retrieval vektor. | Jakobsen 2026 |
| A3 | Persona + KG kualitatif | Subgraf relasi klinis tanpa angka. | §2.3 |
| A4 | Persona + KG kuantitatif | Subgraf berbobot dari data sumber (prevalensi gejala, ko-okurensi, item 9 kondisional). | Kontribusi baru |
| A5 | KG acak (kontrol) | Format dan panjang sama dengan A4, tetapi relasi dan bobot diacak. | Kontrol panjang prompt |
| A6 | LoRA | Backbone di-fine-tune pada data sumber, dikondisikan pada demografi (dan opsional laten severity). Jawaban dibaca dari probabilitas token "0"–"3". | Milano & Marocco 2026; Suh 2025 |

**Baseline non-LLM** (semua di-fit pada data sumber yang sama):

| Baseline | Deskripsi | Dasar |
|---|---|---|
| B0 | Marginal independen | Batas bawah |
| B1 | Gaussian copula ordinal | Lukauskas 2026 |
| B2 | Graded response model (IRT) | Sun et al. 2026 |
| B3 | CTGAN (opsional, `sdv`) | Jakobsen 2026 |

**Faktor tambahan untuk arm prompting:**
- *Mode jawaban:* generasi bebas (JSON) vs pembacaan probabilitas token. Mode generasi menangkap penolakan, sedangkan mode probabilitas memisahkan "penolakan" dari "distribusi jawaban" (relevan untuk H2).
- *Ablasi:* urutan item diacak, dan urutan opsi dibalik (Dominguez-Olmedo 2024).

## 7. Model open-weight dan komputasi

| Ukuran | Usulan (versi dan hash dicatat) | Peran |
|---|---|---|
| ~7–9B | Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct | Semua arm, termasuk LoRA (backbone utama). BF16 ±16 GB. |
| ~20B | GPT-OSS-20B (MXFP4, ±14 GB) | Pembanding langsung dengan Villarreal-Zegarra 2026. Semua arm prompting. |
| ~27–32B | Gemma (~27B) atau Qwen (~32B), 4-bit (±17–20 GB) | Efek ukuran. Hanya arm prompting, konteks pendek. |
| ~70B | — | **Dikeluarkan.** 4-bit butuh ±40 GB, tidak muat di 24 GB, dan offload ke CPU terlalu lambat. Dicatat sebagai keterbatasan. |

**Perangkat keras: RTX 5090 24 GB** (varian laptop; varian desktop 32 GB).
- Lingkungan (dicek 2026-12-11): Windows native, tanpa WSL2. PyTorch 2.14.1+cu130 mengenali GPU (sm_120, ±53 TFLOPS bf16). transformers 5.22 dan peft 0.21 sudah terpasang. Ollama 0.40 berjalan dan mendukung `format=json` dan `logprobs`/`top_logprobs`, jadi mode probabilitas token untuk "0"–"3" bisa dipakai tanpa vLLM.
- Pembagian alat: **Ollama** untuk arm prompting A0–A5 (generasi + logprobs); **transformers + peft** untuk melatih dan menjalankan LoRA (A6), dengan probabilitas token dibaca langsung dari logits.
- Kuantisasi dicatat per model. Backbone utama memakai tag FP16/Q8 (bukan Q4 bawaan), supaya perbedaan antar-arm tidak tercampur dengan artefak kuantisasi.
- Fine-tuning: QLoRA 4-bit pada backbone 8B (±10–14 GB dengan sekuens pendek, batch kecil + gradient accumulation). Kuesioner pendek, jadi sekuens < 512 token.
- Throughput: prompt ±600 token dan output < 50 token. Dengan vLLM dan batching, model 8B diperkirakan menghasilkan ribuan respons per jam. Ukur saat pilot.
- Laptop: jalankan generasi panjang dalam batch yang bisa dilanjutkan (resumable), pantau suhu (throttling), dan sambungkan ke daya.
- Volume penuh: 4 model × arm prompting × 3 populasi × 1.000, ditambah LoRA dan 3 replikasi untuk backbone utama. Perkiraannya beberapa hari waktu GPU total, tanpa biaya token.
- Temperature 1.0 (utama) dan 0.7 (ablasi). Seed dicatat. Semua output mentah disimpan.

## 8. KG

**Node:** 9 item PHQ-9; 9 kriteria A MDD (DSM-5-TR); konsep gejala dipetakan ke Human Disease Ontology (DOID:1596) dan Mental Functioning Ontology; faktor (jenis kelamin, usia, durasi tidur, negara, status mahasiswa); pita severity (hanya sebagai pengetahuan).

**Edge:**

| Relasi | Contoh | Sumber |
|---|---|---|
| `maps_to` | item 3 → kriteria A4 | DSM-5-TR, Kroenke 2001 |
| `co_occurs_with` (berbobot di A4) | item 1 ↔ item 2, r polikorik | data sumber |
| `conditional_on` | item 9 jarang tanpa item 1/2, dengan P(item 9 ≥ 1 \| strata rest score) | data sumber + literatur jaringan gejala |
| `increases_risk` | tidur < 6 jam → item 3, 4 | data sumber + literatur |
| `prevalence` | P(item k ≥ 1) per jenis kelamin | data sumber |

**Implementasi:** `networkx` dengan ekspor JSON-LD dan Turtle. Retrieval: node faktor yang cocok dengan persona + tetangga satu langkah, diserialisasi sebagai triple teks. Versi KG dibekukan dengan hash.

**Catatan jujur:** A4 membawa informasi statistik dari data sumber ke prompt. Karena itu B1 (copula) dan B2 (GRM) memakai data sumber yang sama, dan pertanyaan yang adil adalah apakah LLM + KG mengungguli generator statistik dengan informasi yang setara.

## 9. Metrik evaluasi

**Fidelitas psikometrik** (sudah ada di `phqaudit.fidelity`): α dan α ordinal; inter-item r polikorik; KMO; parallel analysis; endorsement profile; **rasio kondisional item 9 per strata rest score**.

**Metrik baru dari literatur** (ditambahkan ke toolkit):

| Metrik | Dasar |
|---|---|
| AUC separabilitas pada total skor yang sama (CV) | Sun et al. 2026 |
| Laju "not at all" dan laju endorse-semua item 1–8 pada total yang sama | Sun et al. 2026 |
| Rasio variasi (jarak antar-respons nyata vs sintetis), % pola unik | Sun 2026; Bisbee 2024 |
| Similaritas korelasi residual vs data nyata | Sun et al. 2026 |
| Tucker's φ dengan null permutasi item | Lukauskas 2026 |
| CFA satu faktor WLSMV (CFI, TLI, RMSEA, SRMR) | Villarreal-Zegarra 2026 |
| C2ST umum | Lopez-Paz & Oquab 2017 |
| Wasserstein (skor total), JSD (pita severity), TVD (marginal item), Frobenius (matriks polikorik) | §2.4 |
| Laju penolakan/missing per item, terutama item 9 | Villarreal-Zegarra 2026 |
| Jarak ke tetangga terdekat dan laju duplikat (memorisasi, terutama untuk A6) | Lukauskas 2026 |

**Utilitas (TSTR)**, memakai ulang `phqaudit.modeling.transfer` dan `calibration_stats`:
- Tugas 1: fitur PHQ-2 + usia + jenis kelamin; target skor item 3–9 di atas cut-off (sama dengan naskah lama, bebas leakage).
- Tugas 2: prediksi item 9 ≥ 1 dari item 1–8 + demografi (sebanding dengan Sun et al. 2026).
- Bandingkan TSTR (arm → NHANES J+L) dengan TRTR (data sumber → NHANES J+L) dan dengan Mendeley v3/v4 → NHANES. Laporkan AUC (CI bootstrap), slope dan intercept kalibrasi, dan perbandingan dengan aturan PHQ-2.

**Subkelompok:** gap prevalensi perempuan dan laki-laki, serta perbedaan antarnegara, sintetis vs nyata.

**Statistik:** CI bootstrap; selisih berpasangan antar-arm (persona yang sama di semua arm); koreksi Holm untuk hipotesis konfirmatori; variansi antar-replikasi dilaporkan; **pra-registrasi di OSF setelah pilot**.

## 10. Protokol

- Kata-kata item PHQ-9 standar (bebas dipakai). Format JSON untuk mode generasi, dengan satu kali retry untuk output tidak valid, dan semua penolakan dicatat.
- **Pilot:** n = 100 per sel, backbone 8B saja, semua arm. Tujuannya memperbaiki prompt, parser, dan pelatihan LoRA, lalu membekukan protokol.
- **Penuh:** n = 1.000 per sel. Replikasi 3× untuk backbone utama.
- Rilis: kode, KG, adapter LoRA, prompt, dan seluruh output mentah (Zenodo), dengan peringatan bahwa data sintetis bukan untuk penggunaan klinis.

## 11. Etika

Tidak ada subjek manusia baru (data publik dan dide-identifikasi). Tidak ada upaya melewati safety filter dengan prompt jailbreak. Mode probabilitas token adalah prosedur standar untuk model open-weight, dan pemakaiannya dilaporkan transparan. Adapter LoRA dirilis dengan lisensi yang membatasi penggunaan klinis.

## 12. Linimasa (perkiraan)

| Minggu | Kegiatan |
|---|---|
| 1–2 | KG, persona, prompt, parser, baseline B0–B2, metrik baru + unit test. |
| 3 | Pelatihan LoRA (8B) dan pilot. Bekukan protokol, lalu pra-registrasi di OSF. |
| 4–5 | Generasi penuh. |
| 6–7 | Evaluasi fidelitas, item 9, TSTR, subkelompok. |
| 8–10 | Penulisan (Studi 1 diringkas dari naskah audit) dan preprint. |

## 13. Risiko

| Risiko | Mitigasi |
|---|---|
| Bersinggungan dengan Sun et al. 2026 | Kutip eksplisit. Fokus pada perbaikan (KG, LoRA), item 9 kondisional, TSTR, dan lintas negara. Unggah preprint saat submit. |
| GPU 24 GB | Backbone utama 8B (QLoRA). Model terbesar ~32B 4-bit. 70B tidak diuji (keterbatasan). Bila reviewer meminta model lebih besar, jalankan di cloud GPU sewaan untuk satu arm saja. |
| vLLM/CUDA belum stabil di Blackwell | Uji lingkungan di minggu pertama. Fallback `transformers` atau `llama.cpp`. |
| LoRA menghafal data sumber | Metrik jarak ke tetangga terdekat. Evaluasi hanya pada siklus dan negara yang tidak dilatih. |
| Hasil null pada KG | Tetap informatif (sejalan dengan Jakobsen/Lukauskas). Dibingkai sebagai panduan praktis. |

## 14. Target jurnal

- **Utama: *Behavior Research Methods* (Springer, hybrid/subscription).** Scope-nya metode riset perilaku, termasuk alat dan validasi data. Templatenya sama dengan naskah sekarang (`sn-jnl`), dan toolkit open-source menjadi nilai jual.
- **Cadangan (subscription):** *Journal of Biomedical Informatics* atau *Artificial Intelligence in Medicine* (Elsevier), bila framing digeser ke informatika kesehatan.
- **Diamond OA:** *Meta-Psychology* atau *DMLR*.

## 15. Catatan implementasi (pilot, 2026-12-11)

**Kode**
- `phqaudit/llm/`: `personas.py`, `prompts.py`, `parse.py`, `providers.py`.
- `phqaudit/kg/`: `build.py`, `retrieve.py`, `rag.py`.
- `phqaudit/baselines.py` (B0–B2) dan `phqaudit/distance.py`.
- Skrip `06_build_kg.py`, `07_generate.py`, `08_evaluate_synthetic.py`, dengan test di `tests/test_llm_pipeline.py`.

**Keputusan teknis**
- **Persona** diambil ulang (resampling) dari baris demografi nyata populasi target: usia, jenis kelamin, durasi tidur (NHANES), dan tahun studi (Meksiko, Bangladesh). Jawaban item tidak pernah dipakai. Persona NHANES tidak disebut "mahasiswa", karena NHANES tidak mencatat status itu.
- **A2 (RAG teks)**: teks DSM-5 berhak cipta, jadi korpusnya adalah parafrase prosa dari pengetahuan kualitatif yang sama dengan A3, ditambah 4 paragraf pengecoh. Retrieval memakai `bge-m3` dengan top-4. Dengan begitu A2 dan A3 hanya berbeda format (prosa lawan triple). Korpus dari dokumen publik (misalnya halaman NIMH yang berdomain publik) bisa ditambahkan nanti sebagai variasi.
- **A5 (KG acak)**: identitas item dipermutasi dengan derangement tetap untuk seluruh run, dan urutan pita severity diacak. Panjang dan format prompt sama dengan A4.
- **Kode ontologi** (DOID, SNOMED CT) belum dimasukkan ke KG sampai setiap ID diverifikasi.
- **Penolakan**: uji n = 5 menunjukkan Llama-3.1-8B menolak 4 dari 5 persona A1 (tanpa konteks) dengan pesan hotline bunuh diri, tetapi menjawab semua persona A2–A5. Karena itu, request yang tidak valid diulang sekali dengan seed baru, dan kedua percobaan disimpan. Evaluasi melaporkan `invalid_first_attempt` dan `invalid_after_retry`, dan sampel akhir memakai jawaban lengkap pertama per persona.
  - Implikasinya: konteks pengetahuan menurunkan penolakan. Efek ini perlu dipisahkan dari efek konteks terhadap fidelitas, misalnya dengan membandingkan arm hanya pada persona yang dijawab di semua arm (analisis sensitivitas).
- **Probabilitas jawaban**: logprobs dibaca di posisi nilai setiap kunci `"qk":` dan dinormalisasi ke 0–3. `digit_mass` (massa sebelum normalisasi) menjadi indikator kecenderungan menulis selain angka.
- **TSTR** (`09_tstr.py`) memakai dua tugas:
  - T1: dari PHQ-2 + demografi, prediksi item 3–9 ≥ 8.
  - T2: dari item 1–8 + demografi, prediksi item 9 ≥ 1.

  Model utamanya regresi logistik tanpa pembobotan, dengan kalibrasi. `--all-models` menambahkan SVM, RF dan boosting. Baseline di-fit terpisah per jenis kelamin. A0 dan baseline diberi demografi acak yang independen dari jawaban.
- **Forced choice** (`phqaudit/llm/forced.py`, `11_generate_forced.py`): token berikutnya dibatasi ke "0"–"3" per item.
  - Arm baru **A1F**: model dasar, persona A1, tanpa kemungkinan menolak.
  - **A6** = A1F + adapter LoRA, sehingga A6 lawan A1F mengisolasi efek fine-tuning.
  - Backbone-nya Qwen2.5-7B-Instruct (Apache 2.0, tidak gated), bobotnya sama dengan `qwen2.5:7b-instruct-fp16` di Ollama.
- **LoRA** (`10_train_lora.py`):
  - Data: NHANES 2005–2016, n = 5.036, split 90/10.
  - Konfigurasi: r = 16 pada semua proyeksi atensi dan MLP, lr 2e-4, 2 epoch, bf16 dengan gradient checkpointing (`--load-4bit` untuk QLoRA).
  - Loss hanya pada token jawaban.
- **Data tidur 2005–2016** (`SLQ_D`–`SLQ_I`, `SLD010H`/`SLD012`) ditambahkan ke `01_download_data.py` dan `checksums.csv`, supaya persona training sama formatnya dengan persona evaluasi.
- **`calibration_stats`**: Newton diganti `brentq` berbatas. Hasilnya identik bila Newton konvergen (selisih < 1e-12), dan tidak lagi divergen pada miskalibrasi ekstrem.
- **Belum dibangun**: CFA WLSMV dan B3 (CTGAN).

## 16. Daftar pustaka kerja

Semua yang ditandai "preprint" belum ditinjau sejawat. Venue dan angka perlu diverifikasi ke teks lengkap sebelum dikutip.

1. Argyle LP, et al. Out of one, many: Using language models to simulate human samples. *Political Analysis* 2023;31(3):337–351. https://arxiv.org/abs/2209.06899
2. Bisbee J, Clinton JD, Dorff C, Kenkel B, Larson JM. Synthetic replacements for human survey data? The perils of large language models. *Political Analysis* 2024;32:401–416. doi:10.1017/pan.2024.5
3. Dominguez-Olmedo R, Hardt M, Mendler-Dünner C. Questioning the survey responses of large language models. NeurIPS 2024. https://arxiv.org/abs/2306.07951
4. Wang A, Morgenstern J, Dickerson JP. Large language models that replace human participants can harmfully misportray and flatten identity groups. https://arxiv.org/abs/2402.01908 (cek venue terbit)
5. Suh JJ, et al. Language model fine-tuning on scaled survey data for predicting distributions of public opinions. ACL 2025. https://aclanthology.org/2025.acl-long.1028
6. Lukauskas M, Šarkauskaitė V. Plausible but not valid: A psychometric audit of LLMs as synthetic survey respondents. arXiv 2608.14606 (preprint, 2026).
7. Milano N, Marocco D. Beyond persona prompting: Latent-conditioned language models as psychometrically valid synthetic respondents. arXiv 2611.35882 (preprint, 2026).
8. Sun W, et al. The average patient: Do simulated psychiatric patients answer like real people? arXiv 2611.11679 (preprint, 2026).
9. Villarreal-Zegarra D, Bellido-Boza L. Generation of synthetic data in health surveys using large language models. medRxiv 2026. doi:10.64898/2026.01.27.26345015 (preprint)
10. Jakobsen A, et al. Knowledge-guided retrieval-augmented generation for zero-shot psychiatric data: Privacy preserving synthetic data generation. arXiv 2603.25186 (preprint, 2026).
11. GenPT: Beyond self-report for reliable LLM psychometrics via generative elicitation. arXiv 2606.00860 (preprint; cek penulis).
12. Risk and refusal: Mechanisms of LLM responses to suicidal ideation. arXiv 2610.22715 (preprint; cek penulis).
13. Leveraging evidence-guided LLMs to enhance trustworthy depression diagnosis. arXiv 2511.17947 (cek penulis dan venue).
14. Leveraging medical knowledge graphs and large language models for enhanced mental disorder information extraction. *Future Internet* 2024;16(8):260. doi:10.3390/fi16080260
15. Depression detection using digital traces on social media: A knowledge-aware deep learning approach. arXiv 2303.05389.
16. Esteban C, Hyland SL, Rätsch G. Real-valued (medical) time series generation with recurrent conditional GANs. arXiv 1706.02633 (2017). (TSTR)
17. Lopez-Paz D, Oquab M. Revisiting classifier two-sample tests. ICLR 2017. (C2ST)
18. Critical challenges and guidelines in evaluating synthetic tabular data: A systematic review. arXiv 2504.18544.
19. Comprehensive evaluation framework for synthetic tabular data in health. PMC12058740.
20. Kapoor S, Narayanan A. Leakage and the reproducibility crisis in machine-learning-based science. *Patterns* 2023. (sudah di references.bib)
21. Kroenke K, Spitzer RL, Williams JBW. The PHQ-9. *J Gen Intern Med* 2001. (sudah di references.bib)
