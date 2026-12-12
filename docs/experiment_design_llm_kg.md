# Desain Eksperimen: Bisakah Responden Simulasi LLM Menggantikan Sampel Lokal Kecil? Uji PHQ-9 Tingkat Item pada Tujuh Sampel Nyata

Status: draf 5 (2026-12-12). Perubahan dari draf 4:
- Pusat paper pindah dari "LLM meratakan perbedaan negara" ke **pertanyaan praktis**: untuk data PHQ-9 per item di populasi baru, apakah LLM bisa menggantikan sampel nyata kecil?
- Flattening lintas populasi menjadi bagian diagnosis, bukan klaim utama, karena sudah dilaporkan untuk survei umum (Wang 2026).
- Item 9 menjadi hasil utama tersendiri.
- KG, A8, dan LoRA menjadi cara perbaikan yang diuji, bukan kontribusi.
- Klaim dan posisi terhadap studi lain disusun ulang (Bagian 1 dan 2.9).

Draf 4 dan draf 3 ada di riwayat git.
Keputusan yang tetap berlaku: hanya LLM open-weight; audit naskah lama dilebur menjadi studi motivasi singkat.

## 1. Klaim paper

**Judul kerja:** *Can LLM-simulated respondents replace a small local sample? An item-level test with the PHQ-9 across seven real samples*

**Klaim pusat (didukung pilot di tujuh sampel untuk LLM dengan persona demografis; varian LLM yang lebih kuat belum diuji di semua sampel):**

> *For item-level PHQ-9 data in a new population, even ten local respondents are worth more than an LLM prompted with demographics: simulated respondents compress differences between populations and erase suicidal ideation, and knowledge borrowed from another population does not repair this.*

**Masalah.** Data PHQ-9 sintetis dari LLM mulai dipakai, termasuk untuk populasi tanpa survei besar (misalnya Villarreal-Zegarra 2026 di Peru). Peneliti di posisi itu punya dua pilihan: mensimulasikan responden, atau mengumpulkan sampel kecil. Belum ada bukti tingkat item untuk memilih di antara keduanya.

### 1.1 Susunan klaim

| | Klaim | Studi | Bukti saat ini | Yang menggugurkannya |
|---|---|---|---|---|
| **K1 (utama)** | Untuk pola jawaban gabungan PHQ-9, LLM dengan persona demografis bernilai **kurang dari 10 responden lokal**. Korelasi item bisa dipinjam dari populasi lain; tingkat keparahan dan item 9 harus diukur secara lokal. | 3 | **Kuat untuk LLM persona saja** (7 sampel, 3 model, 20 pengambilan; Bagian 1.4). **Belum diuji** untuk LLM yang diberi data lokal, kecuali A8 di Bangladesh. | LLM yang diberi data lokal yang sama (contoh di prompt, A8, LoRA) menyamai copula lokal. |
| **K2 (utama)** | Bila persona hanya berisi demografi, ide bunuh diri (item 9) hilang dari populasi simulasi. | 2 | **Cukup kuat untuk pilot.** 0% di semua 7 sampel pada ketiga model (2.100 responden simulasi). | Item 9 muncul dengan gaya persona, suhu, atau mode jawaban lain yang wajar. |
| **K3 (pendukung)** | LLM menghilangkan sebagian besar jarak antar-populasi; urutannya terjaga sebagian, tergantung model. | 2 | **Sedang.** Kemiringan 0,03 (Qwen), 0,22 (Llama), 0,17 (gpt-oss), ideal 1. Spearman 0,86, 0,82, dan 0,43. Hanya 7 sampel. | Kemiringan mendekati 1 pada model lebih besar atau persona lebih kaya. |
| **K4 (pendukung)** | Pengetahuan dari satu populasi (NHANES) tidak memperbaiki populasi yang jauh berbeda, lewat prompt, decoding, maupun fine-tuning. | 3 | **Sedang.** Bangladesh: semua generator berbasis NHANES C2ST ≥ 0,91. Di Meksiko A8 mencapai 0,68, mungkin kebetulan karena tingkat LLM dekat dengan tingkat Meksiko. | A8 atau LoRA mendekati copula lokal di beberapa sampel. |
| **K5 (motivasi)** | Data PHQ-9 sintetis sudah beredar dan dipakai sebagai data nyata. | 1 | Ada dari naskah audit; **referensi artikel Indonesianya belum dicatat.** | Artikel tersebut ternyata menyebut datanya sintetis. |

### 1.2 Bukti pilot untuk K2 dan K3

Persona *core* (hanya usia, jenis kelamin, mahasiswa atau umum, dan negara), n = 100 per sampel, semua jawaban valid.

| | NHANES | Brasil | Meksiko | Inggris | Lithuania | Bangladesh (1) | Bangladesh (2) |
|---|---|---|---|---|---|---|---|
| **Rerata total, nyata** | 4,7 | 3,2 | 7,1 | 10,1 | 9,9 | 14,4 | 10,7 |
| Qwen2.5-7B | 8,5 | 8,2 | 8,6 | 8,6 | 8,5 | 8,6 | 8,7 |
| Llama-3.1-8B | 5,9 | 6,1 | 7,6 | 7,2 | 7,4 | 8,5 | 7,7 |
| gpt-oss-20B | 8,7 | 9,3 | 11,3 | 10,3 | 10,8 | 10,7 | 11,0 |
| **Item 9 ≥ 1, nyata** | 9% | 5% | 9% | 29% | 30% | 62% | 37% |
| Item 9 ≥ 1, simulasi (ketiganya) | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| Item 9 ≥ 1, nyata, jika total item 1–8 = 7–10 | 18% | 14% | 10% | 17% | 25% | 51% | 33% |

- **Bukan akibat skor sedang.** Baris terakhir menunjukkan bahwa orang nyata dengan skor setingkat simulasi tetap mengendors item 9.
- **Model tahu item 9 tidak nol.** Saat ditanya langsung, perkiraannya 6–9% (Qwen), 4–5% (Llama), dan 8–12% (gpt-oss).
- **Model tidak tahu perbedaan antar-populasi.** Saat ditanya langsung, perkiraan rerata totalnya hampir sama untuk semua sampel (kemiringan −0,01 sampai 0,07). Jadi untuk tingkat keparahan, masalahnya ada pada pengetahuan, bukan hanya pada simulasi.

### 1.3 Yang tidak diklaim

| Bukan klaim kita | Karena sudah ada di |
|---|---|
| LLM menyusutkan variasi atau perbedaan antar-negara | Bisbee 2024; *Cultural Divergence Preservation*; Wang 2026 |
| LLM salah memperkirakan tingkat PHQ suatu populasi | Keough 2026 (PHQ-8, 120 kelompok demografi AS) |
| Jawaban PHQ-9 LLM tidak setara secara psikometrik | Shen & Han 2026; Sun 2026 |
| LLM bisa menyebut distribusi tetapi tidak bisa mengambil sampel darinya | Meister 2025; arXiv 2607.25292 |
| Nilai LLM bisa dinyatakan dalam jumlah responden nyata | Huang 2025; Bang 2026 |
| Copula menyamai atau mengalahkan LLM | Lukauskas & Šarkauskaitė 2026 (satu sampel, kuesioner organisasi) |
| KG atau A8 sebagai metode baru | Pilot tidak mendukungnya |

**Batas bahasa:** tulis "populasi" atau "sampel", bukan "efek negara". Jangan menulis "semua LLM" (hanya tiga model open-weight), "LLM tidak pernah mengendors item 9" (tergantung persona, lihat Sun 2026), atau "sintetis tidak berguna" (yang diuji hanya pengganti data PHQ-9 per item).

### 1.4 Bukti pilot untuk K1

`scripts/16_local_vs_llm.py`: 7 sampel, 20 pengambilan acak, 100 responden per generator. Angka adalah rata-rata antar-sampel. C2ST 0,5 berarti tidak bisa dibedakan dari data nyata.

| Generator | Responden lokal | C2ST | Galat rerata total | Galat item 9 (poin %) |
|---|---|---|---|---|
| Responden nyata (batas terbaik) | – | 0,50 | 0,40 | 2,6 |
| LLM persona: Llama / gpt-oss / Qwen | 0 | 0,95 / 0,98 / 1,00 | 2,7 / 2,7 / 3,0 | 25,9 |
| Gabungan sampel lain, tanpa LLM | 0 | 0,68 | 3,7 | 18,7 |
| Copula lokal | 10 | 0,89 | 1,5 | 9,7 |
| Copula lokal | 25 / 50 / 100 / 200 | 0,74 / 0,65 / 0,59 / 0,56 | 1,0 / 0,7 / 0,6 / 0,5 | 6,6 / 5,6 / 4,4 / 3,3 |
| Copula lokal + korelasi pinjaman | 10 | 0,67 | 2,0 | 11,3 |
| Copula lokal + korelasi pinjaman | 25 / 50 / 100 / 200 | 0,64 / 0,61 / 0,58 / 0,57 | 1,2 / 0,9 / 0,6 / 0,5 | 7,0 / 5,5 / 4,5 / 3,7 |

- Copula dengan korelasi pinjaman mengalahkan LLM terbaik pada C2ST di semua pengambilan dan semua sampel, sejak n = 10.
- Data gabungan dari sampel lain, tanpa LLM dan tanpa data lokal, juga mengalahkan LLM pada C2ST, tetapi galat rerata totalnya lebih besar daripada LLM. Data lokal terutama memperbaiki tingkat keparahan dan item 9.
- Copula biasa gagal di-fit pada 28 dari 140 pengambilan di n = 10 dan 12 dari 140 di n = 25; kegagalan ini tidak ikut dalam rata-rata.
- **Batas:** LLM di sini tidak menerima data lokal, jadi ini perbandingan terlemah untuk LLM. Analisisnya eksploratif. Gabungan sampel lain untuk Bangladesh memuat sampel Bangladesh lainnya.

## 2. Landasan previous work

### 2.1 LLM sebagai responden survei ("silicon samples")

| Studi | Temuan yang relevan untuk desain |
|---|---|
| Argyle et al. 2023, *Political Analysis* | Memperkenalkan *silicon sampling* dan *algorithmic fidelity*. Dasar arm persona. |
| Bisbee et al. 2024, *Political Analysis* 32:401–416 | Rata-rata cocok, tetapi **variasi lebih kecil** daripada survei nyata, dan hasil berubah antarversi model. Dasar H1 dan pemakaian model open-weight dengan versi beku. |
| Dominguez-Olmedo et al. 2024, NeurIPS | Jawaban LLM dipengaruhi urutan dan label opsi. Classifier hampir sempurna membedakan jawaban LLM dari sensus. Dasar ablasi urutan dan metrik C2ST. |
| Wang, Morgenstern & Dickerson (arXiv 2402.01908) | LLM **meratakan** kelompok identitas. Dasar RQ subkelompok. |
| Suh et al. 2025, ACL (SubPOP) | Fine-tuning pada data survei mengurangi jarak Wasserstein 32–46% dibanding prompting. Dasar A6. |
| Lukauskas & Šarkauskaitė 2026 (arXiv 2608.14606, preprint) | 37 LLM pada kuesioner organisasi. **Gaussian copula setara atau lebih baik dari LLM terbaik**, dan Tucker's φ sering tidak berbeda dari null permutasi. Dasar B1 dan uji φ dengan null. |
| Milano & Marocco 2026 (arXiv 2611.35882, preprint) | LoRA + prefix yang dikondisikan laten trait mereproduksi struktur faktor jauh di atas persona prompting. Dasar A6 dan pembacaan probabilitas token. |

### 2.2 LLM dan kuesioner kesehatan mental

| Studi | Temuan | Celah yang tersisa |
|---|---|---|
| **Sun et al. 2026, "The Average Patient"** (arXiv 2611.11679, preprint) | 17 LLM menjawab PHQ-9 sebagai pasien dengan keparahan tertentu, dibandingkan dengan delapan sampel manusia, terutama NHANES (N = 41.714). Pada total skor yang sama, model hampir tidak pernah menjawab "not at all", dan variasinya 1,5–11× lebih kecil. Endorsement item 9 sangat tergantung persona (dari sekitar 1% sampai 99% pada GPT-4o-mini). Memberi profil gejala nyata memulihkan setengah sampai dua pertiga variasi. | Keparahan diberikan di prompt; tidak menguji pengetahuan tentang populasi, dan tidak membandingkan LLM dengan generator dari sampel lokal. |
| **Keough 2026** (arXiv 2604.17359, preprint) | 4 LLM, 120 kelompok demografi, PHQ-8 lawan NHANES. Skor simulasi terlalu tinggi 2,8–5,5 poin. | PHQ-8 tidak memuat item 9; hanya AS. |
| **Shen & Han 2026** (CLPsych 2026) | 4 LLM open-weight, PHQ-9 dan GAD-7. Konsistensi internal tinggi, tetapi gagal invariansi skalar dan banyak DIF. | Pembanding PHQ-9 hanya NHANES; tanpa perbaikan. |
| Villarreal-Zegarra & Bellido-Boza 2026 (medRxiv, preprint) | GPT-OSS-20B dengan persona Peru. CFA "optimal", tetapi **item 9 hilang pada 30,1% responden**. | Tidak ada pembanding PHQ-9 nyata tingkat item dan tidak ada baseline non-LLM. |
| Jakobsen et al. 2026 (arXiv 2603.25186, preprint) | RAG atas teks DSM-5/ICD-10 untuk skala kecemasan. Pengetahuan teks membantu sebagian, tetapi **CTGAN tetap lebih dekat**. | Retrieval teks, bukan KG terstruktur; statis, bukan per item. |
| GenPT (arXiv 2606.00860, preprint) | LLM bergeser ke arah "sehat" pada item ide bunuh diri. | Mendukung H2. |
| "Risk and Refusal" (arXiv 2610.22715, preprint) | Mekanisme penolakan LLM terhadap konten ide bunuh diri. | Dasar pencatatan penolakan. |

### 2.3 Integrasi KG dan LLM

| Studi | Relevansi |
|---|---|
| Pan et al. 2024, *IEEE TKDE* (roadmap) | Taksonomi KG-enhanced LLM: saat pre-training, saat inferensi (prompt/retrieval), dan untuk interpretabilitas. Paper ini menguji kategori inferensi dan menambah injeksi di decoding. |
| Think-on-Graph, Sun et al. ICLR 2024 | LLM menelusuri KG secara iteratif, langkah demi langkah. Analog A7: retrieval diperbarui setelah setiap jawaban. |
| GraphRAG, Edge et al. 2024 | Retrieval berbasis struktur graf, bukan potongan teks. Dasar perbandingan A2 (RAG teks) lawan A3/A4 (KG). |
| Decoding on Graphs (DoG), Li et al. ACL 2025 | KG membatasi decoding LLM supaya output sesuai graf. Dasar konseptual A8 (KG di tahap decoding). |
| Fan et al. NeurIPS 2024, "Dynamic Logits Fusion" | Fusi logit beberapa model saat inferensi tanpa melatih ulang. Dasar teknik A8. |
| Hinton 2002, *Neural Computation* | Product of experts. A8 adalah PoE dua ahli dengan bobot α. |
| Geng et al. EMNLP 2023; Park et al. NeurIPS 2024 (Grammar-Aligned Decoding) | Constrained decoding menjamin format, tetapi **mendistorsi distribusi** model. Ini relevan karena A1F, A4F, A6, A7, A8 membatasi token ke "0"–"3". Distribusi dibaca dari logits lalu dinormalisasi ulang di 4 token, dan `digit_mass` dilaporkan. |
| AutoElicit, Capstick et al. ICML 2025 | LLM sebagai pemberi prior untuk model statistik. Arah sebaliknya dari A8, tempat KG memberi prior bagi LLM; keduanya relevan untuk diskusi. |
| MedKGEval (arXiv 2510.12224, preprint) | Pasien simulasi yang digerakkan KG untuk evaluasi LLM medis. Paling dekat secara konsep, tetapi untuk dialog klinis, bukan distribusi kuesioner. |
| Konstruksi KG klinis multi-LLM (arXiv 2601.01844, preprint) | Contoh pipeline konstruksi KG klinis; berbeda dari KG kami yang dibangun dari standar dan data. |

### 2.4 Pengetahuan untuk data sintetis dan ML

| Studi | Relevansi |
|---|---|
| Karpatne et al. 2017, *IEEE TKDE* (theory-guided data science); Karpatne et al. 2024 (KGML review, arXiv 2403.15989) | Kerangka *knowledge-guided ML*: pengetahuan domain masuk lewat input, arsitektur, loss, atau output. A3/A4/A7 = input, A8 = output. |
| GReaT, Borisov et al. ICLR 2023 | LLM sebagai generator data tabular, dengan kolom disusun berurutan. Pembanding konseptual untuk generasi per item. |
| PrivBayes (Zhang et al. 2017); DataSynthesizer (Ping et al. SSDBM 2017) | Generator berbasis jaringan Bayes bersyarat. B4 adalah varian sederhana yang memakai tabel yang sama dengan KG. |

### 2.5 PHQ-9, jaringan gejala, dan ontologi

| Sumber | Dipakai untuk |
|---|---|
| Kroenke et al. 2001 | Item, skoring, pemetaan ke kriteria DSM. |
| Samejima 1969 (GRM) | Lapisan psikometrik: parameter a dan b per item; juga B2. |
| Park et al. 2022 (jaringan PHQ-9, Korea, n = 8.741); Núñez et al. 2024, *European Psychiatry* | Struktur jaringan gejala PHQ-9; dasar edge korelasi parsial dan pembanding kualitatif. |
| Human Disease Ontology (Schriml et al. 2022, *NAR*) | DOID:1596 (depressive disorder), DOID:1470 (major depressive disorder). Sudah diverifikasi. |
| LOINC | Panel PHQ-9 44249-1, skor total 44261-6, kode jawaban LA6568-5…LA6571-9. **Kode item q2–q9 belum diverifikasi** (diambil dari urutan anggota panel HL7 US Core); di KG ditandai `loinc_verified=False`. |

### 2.6 Evaluasi data sintetis

| Studi | Dipakai untuk |
|---|---|
| Esteban et al. 2017 | TSTR. |
| Lopez-Paz & Oquab 2017, ICLR | C2ST. |
| Tinjauan sistematis evaluasi data tabular sintetis (arXiv 2504.18544) | Taksonomi fidelity, utility, privacy. |

### 2.7 Kesesuaian budaya dan flattening pada LLM

| Studi | Relevansi |
|---|---|
| *Cultural Divergence Preservation* (arXiv 2609.29928, preprint) | Mendefinisikan "flattening" (perbedaan antar-negara menyusut) dan "caricature" (membesar). Menunjukkan JSD dan metrik fidelity biasa tidak menangkapnya. Metriknya dipakai di sini. Penulisnya juga mengingatkan bahwa perbedaan negara bercampur dengan tahun survei, terjemahan, gaya respons, dan komposisi sampel. |
| Wang 2026 (arXiv 2609.16395, preprint) | 30 negara, 42 item European Social Survey. Nama negara menaikkan korelasi rerata negara dari −0,03 ke 0,52, jaraknya tetap menyusut, dan rata-rata negara tetangga tanpa LLM lebih akurat. |
| Pataranutaporn et al. 2025, *PNAS* | Kesejahteraan 64.000 orang di 64 negara. LLM kalah dari regresi biasa, dan galat terbesar ada di negara yang kurang terwakili. |
| *Nature Human Behaviour* 2026, 74 negara | Respons simulasi LLM adalah proxy lemah untuk preferensi ekonomi; perbedaan budaya gagal ditangkap, terutama di negara berpendapatan rendah. |
| AlKhamissi et al. 2024 (arXiv 2402.13231); EMNLP 2025 | Jawaban LLM lebih dekat ke negara Barat. |
| Wang, Morgenstern & Dickerson (arXiv 2402.01908) | LLM meratakan kelompok identitas. |
| Matching-LLM (arXiv 2411.01582) | Data survei historis sebagai jangkar memperbaiki sebagian perbedaan antar-negara. Analog dengan perbaikan "sampel target kecil". |
| Lukauskas & Šarkauskaitė 2026 | Instrumen yang diterjemahkan butuh uji invariansi pengukuran. |
| Invariansi PHQ-9 lintas negara: empat negara Eropa (PMC8886334); mahasiswa kedokteran sembilan negara (PubMed 42863429) | PHQ-9 mencapai invariansi pada sampel manusia, jadi perbedaan antar-negara di data nyata bisa ditafsirkan. |

### 2.8 Data sintetis dengan data sangat sedikit

| Studi | Relevansi |
|---|---|
| CLLM, Seedat et al. ICML 2024 | LLM + kurasi mengungguli generator lain pada n < 100. Pilot kita menunjukkan sebaliknya untuk PHQ-9. |
| JMIR AI 2025 (e65729) | Copula dan synthpop mengungguli deep learning di berbagai ukuran sampel. |
| JMIR 2026 (e88678) | Resampling sederhana menyamai generator kompleks pada n = 50–350. |
| *Valid Survey Simulations with Limited Human Data* (arXiv 2510.11408; ACL 2026); Ludwig et al. (NBER) | Sampel manusia kecil untuk mengoreksi LLM, tetapi pada estimasi agregat, bukan data tingkat responden. |
| Meister et al. NAACL 2025; arXiv 2607.25292 | LLM bisa menyebutkan distribusi tetapi tidak bisa mengambil sampel darinya. Menjelaskan kegagalan pengetahuan di prompt (A4F, A7, A7b). |

### 2.9 Posisi paper

**Kalimat posisi:**

> *Prior audits ask whether simulated PHQ answers look human, and prior "worth" studies ask how many respondents an LLM replaces when estimating opinion shares. We join the two: for a clinical instrument, at the level of whole answer patterns, across seven real samples, we ask whether an LLM is worth more than the small local sample a researcher could collect instead.*

**Studi terdekat:**

| Studi | Yang dijawab | Beda dengan paper ini |
|---|---|---|
| **Keough 2026** (arXiv 2604.17359, preprint) | 4 LLM, 120 kelompok demografi, PHQ-8 lawan NHANES: skor simulasi terlalu tinggi 2,8–5,5 poin | Memakai **PHQ-8, jadi item 9 tidak ada**; hanya AS; tidak membandingkan dengan sampel lokal |
| **Sun 2026** (arXiv 2611.11679, preprint) | 17 LLM sebagai *pasien* dengan keparahan yang ditentukan, dibandingkan pada total yang sama. Menambah pasien simulasi ke 50–200 responden NHANES sedikit menaikkan AUC prediksi item 9, tetapi memperburuk Brier score mulai n = 100 | Keparahan **diberikan** di prompt, jadi tidak menguji apakah LLM tahu tingkat suatu populasi; tidak membandingkan LLM dengan generator dari sampel lokal antar-populasi |
| **Shen & Han 2026** (CLPsych) | 4 LLM open-weight, PHQ-9 dan GAD-7: gagal invariansi skalar, banyak DIF | Persona sehat/ringan/berat; pembanding PHQ-9 hanya NHANES; tanpa perbaikan |
| **Wang 2026** (arXiv 2609.16395, preprint) | 30 negara, 42 item European Social Survey: urutan negara sebagian terjaga, jaraknya menyusut; rata-rata negara tetangga mengalahkan LLM | Survei umum, bukan instrumen klinis; menilai rerata per negara dan jawaban per orang, tanpa sampel lokal kecil |
| **Bang 2026** (arXiv 2611.38214, preprint); **Huang 2025** (arXiv 2502.17773) | Nilai LLM setara 6–23 responden untuk proporsi jawaban (Bang); kerangka ukuran sampel efektif (Huang) | Estimasi **proporsi per pertanyaan**, bukan pola jawaban gabungan per responden; tanpa instrumen depresi |
| **Kim 2026** (arXiv 2611.14526, preprint) | Partial pooling mengalahkan responden sintetis pada sampel kecil (panel media Korea, praregistrasi) | Estimasi per segmen, bukan data tingkat responden; bukan kesehatan mental |
| **Choi 2026** (arXiv 2606.28963, preprint) | Pilot n = 74: fine-tuning memberi fidelitas paling seimbang | Satu survei misinformasi, satu ukuran sampel |
| **Lukauskas & Šarkauskaitė 2026** (arXiv 2608.14606, preprint) | LLM terbaik setara copula dari responden lain | Satu sampel (n = 263), tanpa variasi ukuran sampel. Penulisnya menyebut PHQ-9 sebagai kerja lanjutan |

**Celah yang diisi** (sejauh penelusuran ini; penelusuran sistematis belum dilakukan):
1. Titik impas LLM lawan sampel lokal untuk **pola jawaban gabungan** instrumen klinis, bukan proporsi per pertanyaan.
2. Pengujian **item 9 pada tingkat populasi** dengan persona demografis, di sampel nyata yang prevalensinya 5–62%.
3. Perbandingan **pengetahuan pinjaman lawan data lokal** pada model dan sampel yang sama.

**Sumbangan untuk tiga pembaca:**

| Pembaca | Yang didapat |
|---|---|
| Peneliti metode survei | Aturan praktis: pada n berapa sampel lokal lebih baik daripada LLM |
| Peneliti kesehatan mental | Bukti bahwa data simulasi tidak layak untuk item bunuh diri |
| Editor dan penelaah | Uji yang bisa dipakai untuk memeriksa data PHQ-9 yang diduga sintetis |

**Penilaian kebaruan:** sedang. Paper ini menggabungkan dan memperluas dua jalur riset, bukan menemukan fenomena baru. Kekuatannya bergantung pada K1, yang masih harus diuji terhadap LLM yang diberi data lokal yang sama.

**Keberatan penelaah yang paling mungkin:**

| Keberatan | Jawaban atau uji yang dibutuhkan |
|---|---|
| "Tentu saja data lokal menang" | Yang dilaporkan adalah *berapa* yang dibutuhkan: n = 10, 25, 50, 100, 200 |
| "Pembandingnya tidak adil, LLM tidak diberi data lokal" | A8 dengan KG target memakai n yang sama. Tambahkan LLM dengan contoh jawaban lokal di prompt, karena di Sun 2026 lima lembar jawaban nyata paling banyak menurunkan separabilitas |
| "Data negara lain tanpa LLM mungkin sudah cukup" | Untuk pola jawaban, sebagian ya (C2ST 0,68), dan itu tetap mengalahkan LLM. Untuk tingkat keparahan dan item 9, tidak (Bagian 1.4) |
| "Item 9 nol hanya karena format prompt" | Ulangi dengan beberapa gaya persona, suhu, dan mode jawaban |
| "Modelnya kecil" | Tambahkan satu model sekitar 30B |
| "Negara bercampur dengan jenis sampel" | Klaim dibatasi pada sampel; dua sampel Bangladesh sebagai pembanding |

## 3. Pertanyaan riset dan hipotesis

**Bagian A: diagnosis (LLM saja, persona per negara)**

| RQ | Pertanyaan | Hipotesis |
|---|---|---|
| RQ1 | Apakah perbedaan **tingkat** keparahan antar-populasi dipertahankan? | H1: flattening. Kemiringan regresi rerata LLM terhadap rerata nyata per sampel < 1, dan metrik CDP menunjukkan penyusutan. |
| RQ2 | Apakah **urutan** antar-populasi dipertahankan? | H2: urutan sebagian terjaga (Spearman > 0) walaupun jaraknya menyusut. *Diubah setelah pilot: hipotesis awal adalah urutannya rusak, tetapi pilot memberi Spearman 0,43–0,86.* |
| RQ3 | Apakah **profil item** dipertahankan? | H3: item 9 hampir tidak pernah diendors pada persona demografis, jauh di bawah responden nyata dengan total item 1–8 yang sama; profil gejala somatik dan afektif per sampel tidak tereproduksi. |
| RQ4 | Apakah ukuran model atau cara menulis persona mengubah flattening? | H4: model lebih besar (gpt-oss-20B) dan persona dengan konteks negara yang lebih kaya mengurangi flattening, tetapi tidak menghilangkannya. |

**Bagian B: perbaikan**

| RQ | Pertanyaan | Hipotesis |
|---|---|---|
| RQ5 | Apakah pengetahuan dari satu negara (NHANES) memperbaiki negara lain? Lewat prompt (A4F, A7b), decoding (A8), atau fine-tuning (A6). | H5: tidak ada yang mengembalikan perbedaan antar-negara, karena pengetahuannya dari satu negara. Pengetahuan di prompt bahkan memperburuk fidelitas. |
| RQ6 (utama) | Dengan sampel target kecil (n = 10, 25, 50, 100, 200), generator mana yang terbaik, dan apakah LLM membantu? | H6: copula dengan korelasi pinjaman mengalahkan semua varian LLM, termasuk yang diberi data lokal yang sama, sejak n = 10. *Diubah setelah pilot.* |
| RQ7 | Apakah data hasil perbaikan berguna untuk melatih model per negara? | H7: TSTR dari generator dengan sampel target mendekati TRTR; LLM saja tidak. |

**Analisis utama:**
- Flattening: regresi rerata LLM per sampel terhadap rerata nyata, dan metrik CDP.
- Urutan: Spearman.
- Fidelitas per sampel: C2ST, rasio item 9 kondisional, profil item.
- Bagian B memakai desain sampel kecil bertingkat (n = 10 ⊂ 25 ⊂ 50 ⊂ 100 ⊂ 200, evaluasi pada sisa data), diulang untuk setiap sampel dengan beberapa pengambilan acak. Pembanding tambahan: data gabungan dari sampel lain tanpa LLM.

Hasil pilot sampel kecil Bangladesh (Bagian 15) sudah mendukung H6: copula C2ST 0,74/0,66/0,64 untuk n = 50/100/200; A8 dengan KG target 0,80/0,74/0,69.

## 4. Struktur paper

- **Studi 1 (motivasi, singkat):** dataset PHQ-9 "sintetis" di Mendeley gagal pada uji item 9 kondisional dan sudah dipakai sebagai data nyata. Isinya dari naskah audit: satu tabel, satu gambar, detail di lampiran.
- **Studi 2 (diagnosis):** apa yang hilang bila LLM mensimulasikan populasi, pada 7 sampel utama dari 6 negara (RQ1–RQ4; K2, K3).
- **Studi 3 (inti):** pengetahuan dari satu populasi lawan sampel target kecil, di semua sampel utama (RQ5–RQ7; K1, K4).
- Rilis: toolkit `phqaudit`, prompt, KG, adapter LoRA, dan seluruh output mentah. Data nyata tidak didistribusikan ulang kecuali lisensinya mengizinkan.

## 5. Data referensi

**Sampel nyata dengan data PHQ-9 per item** (dicek 2026-12-12):

| Negara | Sumber | n | Populasi | Rerata total | Item 9 ≥ 1 | Jenis kelamin / usia | Lisensi / akses | Status |
|---|---|---|---|---|---|---|---|---|
| AS | NHANES 2017–2023 (J, L) | 1.238 (18–25) | Dewasa muda, populasi umum | 4,7 | 9% | ya / ya | domain publik | dipakai |
| Brasil | PNS 2019 (IBGE), N010–N018 | 9.516 (18–25) dari 90.846 | Dewasa muda, survei rumah tangga | 3,2 | 5% | C006 / C008 | data publik IBGE, unduh bebas | dipakai; **urutan item PNS berbeda dari PHQ-9** (item 1–9 = N012, N016, N010, N011, N014, N017, N013, N015, N018), dan opsi kedua berbunyi "kurang dari separuh hari" |
| Meksiko | figshare 1305817 | 771 | Mahasiswa kedokteran swasta, 2014 | 7,2 | 9% | ya / ya | CC BY 4.0 | dipakai |
| Inggris | Akram et al. 2023, *Sci Data*; figshare 24052236 | 1.346 (18–30) dari 1.408 | Mahasiswa, 2018–2019 (sebelum COVID) | 10,1 | 29% | ya / ya (18–56) | artikel CC BY 4.0 dan menyatakan data tersedia untuk peneliti lain; API figshare tidak mencantumkan lisensi, jadi tidak didistribusikan ulang | dipakai |
| Lithuania | PLOS ONE 2022, 0263027, S1 Dataset | 1.285 (18–30) dari 1.358 | Mahasiswa, 2020–2021 | 9,9 | 30% | ya / ya (18–57) | CC BY 4.0 (PLOS) | dipakai |
| Bangladesh (1) | Syeed et al.; figshare 25771164 | 2.028 | Mahasiswa 15 universitas, kerangka waktu "dalam satu semester" | 14,4 | 62% | ya / kelompok usia | CC BY 4.0 | dipakai |
| Bangladesh (2) | PLOS ONE 2022, 0269634, S1 Dataset | 677 | Mahasiswa, 2020–2021 (COVID) | 10,7 | 37% | ya / ya (18–29) | CC BY 4.0 (PLOS) | dipakai |
| Kenya | Dryad 10.5061/dryad.6q573n6b9 | 300 | Perempuan muda 18–24 di Kenya barat, studi HIV/PrEP, 2023–2024 | 5,0 | 16% | semua perempuan / 18–20 atau 21–24 | CC0; unduh perlu login | sampel tambahan saja; **versi remaja, item 1↔2 dan 4↔5 tertukar dari PHQ-9** |

**Tidak dipakai:**
- Jepang (Ito et al. 2015): hanya skor total.
- Zenodo 20192086: Meksiko, tetapi instrumennya BDI, bukan PHQ-9.
- figshare 12868154 (Bangladesh n = 476): hanya tabel ringkasan.
- Mendeley kkzjk253cy: dataset sintetis dari Studi 1.
- Belum ada data PHQ-9 per item yang terbuka dari Indonesia atau Asia Timur.

**Peran data:**

| Peran | Dataset |
|---|---|
| Sumber pengetahuan "satu negara" (KG, LoRA, B0–B4) | NHANES 2005–2016, usia 18–25, n = 5.036 |
| Evaluasi diagnosis dan perbaikan | 7 sampel utama; Kenya hanya tambahan |
| Sampel kalibrasi kecil (Studi 3) | Diambil dari setiap sampel nyata, sisanya untuk evaluasi |
| Anchor negatif | Mendeley v3, v4 |

**Confound penting:** negara bercampur dengan jenis populasi (mahasiswa lawan umum), tahun (sebagian saat COVID), kerangka waktu item, dan bahasa instrumen. Mitigasinya:
- Persona *core* memakai kalimat yang sama untuk semua sampel: usia, jenis kelamin, mahasiswa atau populasi umum, dan negara (`--persona core`). Varian *context* yang menambah tahun survei dan masa COVID masih rencana, untuk RQ4.
- Ada dua sampel Bangladesh sebagai replikasi dalam negara.
- Ada kontras mahasiswa lawan populasi umum (AS dan Brasil umum; Inggris, Lithuania, dan Bangladesh mahasiswa).
- Klaimnya dibatasi pada "sampel", bukan "negara".

## 6. Kondisi generasi

Semua arm memakai backbone yang sama (Qwen2.5-7B-Instruct untuk arm forced choice; Llama-3.1-8B dan Qwen2.5-7B untuk arm Ollama), supaya perbedaan antar-arm tidak tercampur dengan perbedaan model.

**Arm LLM**

| Arm | Nama | Mode | Pengetahuan | Dasar |
|---|---|---|---|---|
| A0 | Naive batch | generasi JSON | — | Meniru dataset Studi 1 |
| A1 | Persona | generasi JSON | — | Argyle 2023; Sun 2026 |
| A2 | Persona + RAG teks | generasi JSON | prosa, statis | Jakobsen 2026; GraphRAG |
| A3 | Persona + KG kualitatif | generasi JSON | triple tanpa angka, statis | §2.3 |
| A4 | Persona + KG kuantitatif | generasi JSON | triple berbobot, statis | Pan 2024 |
| A5 | KG acak (kontrol) | generasi JSON | seperti A4, identitas item diacak | Kontrol panjang prompt |
| A1F | Persona | forced choice | — | LLM saja; titik α = 1 |
| A4F | KG kuantitatif | forced choice | statis | A4 tanpa penolakan |
| **A7** | **KG retrieval sekuensial** | forced choice | **dinamis per item**, bergantung pada jawaban sebelumnya | Think-on-Graph |
| A7b | KG retrieval sekuensial, netral | forced choice | dinamis per item, hanya satu baris tabel P(0–3) bersyarat; tanpa kata gejala, tanpa jawaban yang diulang | Ablasi A7 (ditambahkan setelah pilot) |
| **A8** | **Fusi KG–LLM** | forced choice | **di decoding**: p ∝ p_LLM^α · p_KG^(1−α) | PoE; Fan 2024; DoG |
| A6 | LoRA | forced choice | parametrik (fine-tuning pada sumber) | Milano & Marocco 2026; Suh 2025 |

**Baseline non-LLM** (semua di-fit pada data sumber yang sama):

| Baseline | Deskripsi | Dasar |
|---|---|---|
| B0 | Marginal independen | Batas bawah |
| B1 | Gaussian copula ordinal | Lukauskas 2026 |
| B2 | Graded response model | Sun 2026 |
| **B4** | **Rantai jumlah parsial**: tabel P(item j \| jumlah item sebelumnya) dari lapisan populasi KG, tanpa LLM. Identik dengan A8 pada α = 0. | PrivBayes; KG ini |
| B3 | CTGAN (opsional) | Jakobsen 2026 |

**Kontras utama** (pasangan dengan persona yang sama):

| Kontras | Mengisolasi |
|---|---|
| A4F − A1F | KG statis di prompt |
| A7 − A4F | retrieval dinamis lawan statis |
| A7 − A7b | cara fakta ditulis (kata gejala dan jawaban diulang) lawan angka saja |
| A7b − A8 | tabel yang sama di prompt lawan di decoding |
| A8(α) − A1F, A8(α) − B4 | kontribusi KG dan kontribusi LLM |
| A5 − A4 | isi KG lawan panjang prompt |
| A3 − A2 | struktur lawan prosa |
| A6 − A1F | fine-tuning |

**Ablasi:** urutan item diacak, urutan opsi dibalik (Dominguez-Olmedo 2024), temperature 0,7. Untuk A7: hanya lapisan populasi lawan semua lapisan.

## 7. Model open-weight dan komputasi

| Ukuran | Model | Peran |
|---|---|---|
| ~7–8B | Qwen2.5-7B-Instruct (transformers + Ollama fp16), Llama-3.1-8B-Instruct (Ollama fp16) | Backbone utama. Qwen untuk semua arm forced choice dan LoRA. |
| ~20B | GPT-OSS-20B | Pembanding dengan Villarreal-Zegarra 2026; arm Ollama saja. |
| ~70B | — | Dikeluarkan (tidak muat di 24 GB). Dicatat sebagai keterbatasan. |

**Perangkat keras:** RTX 5090 Laptop 24 GB, Windows native, PyTorch 2.14.1+cu130, transformers 5.27, peft 0.22, Ollama 0.40.
- Arm A0–A5 memakai Ollama (generasi + logprobs).
- Arm forced choice (A1F, A4F, A6, A7, A8) memakai transformers, dengan probabilitas "0"–"3" dibaca dari logits.
- Biaya relatif: A8 ≈ A1F, karena prompt-nya sama dan fusi dilakukan di luar model. A7 paling mahal karena konteks berubah per item (9× prefill per responden).

**Perkiraan waktu GPU penuh: ~60–75 jam** (± 3–4 hari kontinu), atau lebih cepat dengan `OLLAMA_NUM_PARALLEL` untuk arm Ollama. Angka A7/A8 akan diukur ulang saat pilot forced choice.

## 8. KG tiga lapisan

Implementasi `phqaudit/kg/build.py` pada `networkx.MultiDiGraph`, diekspor ke JSON-LD dan Turtle (namespace `urn:phqkg:`, ID node di-URL-encode). Versi dibekukan dengan hash isi (saat ini `805ff4444dd2`: 43 node, 209 edge).

| Lapisan | Node | Edge | Sumber | Dipakai oleh |
|---|---|---|---|---|
| Kualitatif | 9 item, 9 kriteria DSM-5, klaster gejala, faktor | `maps_to`, `belongs_to`, `co_occurs_with`, `rarely_without` | Kroenke 2001, DSM-5 | A3, A4, A7 |
| Kuantitatif | (sama) | bobot prevalensi per jenis kelamin, r polikorik, item 9 kondisional, pita severity | data sumber | A4, A5 |
| Ontologi (21 edge) | DOID:1596, DOID:1470, panel dan item LOINC, kode jawaban | `has_code`, `is_a`, `answer_code` | DOID, LOINC | Interoperabilitas, rilis |
| Psikometrik (16 edge) | atribut `grm_a`, `grm_b` di node item | `conditionally_associated_with` (korelasi parsial ≥ 0,10) | GRM dan jaringan gejala dari data sumber | A7 |
| Populasi (108 edge) | strata jenis kelamin × usia (18–21, 22–25) × tidur (< 7, 7–8, ≥ 9 jam), n ≥ 30 | `endorses` (laju item ≥ 1 per strata); tabel bersyarat per jenis kelamin di metadata graf | data sumber | A7, A8, B4 |

**Contoh fakta A7** sebelum item 9, untuk persona perempuan 18 tahun dengan tidur 5 jam dan jawaban [1,0,2,2,0,1,0,0]:
```
- among female, 18-21, under 7 hours (n = 402) | q9 is answered 'several days' or more by | 4%
- women whose answers to q1-q8 sum to 6-9 (n = 336) | answer q9 | not at all 90%, several days 8%, ...
- q6 (your answer: several days) | is linked to q9 in the symptom network | partial correlation 0.32
- q9 | is rarely present without | q1 (your answer: several days)
```
Prior KG untuk A8 pada kasus ini adalah [0,90, 0,08, 0,02, 0,01].

**Catatan jujur:**
- A4, A7 dan A8 membawa informasi statistik dari data sumber. Karena itu B1, B2 dan B4 memakai data sumber yang sama, dan pertanyaan yang adil adalah apakah LLM + KG mengungguli generator statistik dengan informasi setara. Di populasi sumber jawabannya mungkin tidak; karena itu uji transfer menjadi penting.
- Prior A8 hanya bergantung pada jenis kelamin dan jumlah jawaban sebelumnya. Strata usia dan tidur hanya masuk lewat A7.

## 9. Metrik evaluasi

**Fidelitas** (`phqaudit.fidelity`, `phqaudit.distance`):

| Metrik | Dasar |
|---|---|
| Rasio item 9 kondisional per strata rest score | naskah audit |
| AUC separabilitas pada total skor yang sama; laju "not at all" dan endorse-semua | Sun 2026 |
| Rasio variasi, % pola unik | Sun 2026; Bisbee 2024 |
| Similaritas korelasi residual | Sun 2026 |
| Tucker's φ dengan null permutasi | Lukauskas 2026 |
| C2ST | Lopez-Paz & Oquab 2017 |
| Wasserstein (total), JSD (pita), TVD (marginal), Frobenius (polikorik) | §2.6 |
| Laju penolakan sebelum dan sesudah retry; `digit_mass` pada forced choice | Villarreal-Zegarra 2026; Geng 2023 |
| Jarak ke tetangga terdekat, laju duplikat (A6, B4) | Lukauskas 2026 |

**Utilitas (TSTR)**, memakai `phqaudit.modeling.transfer` dan `calibration_stats`:
- T1: dari PHQ-2 + demografi, prediksi skor item 3–9 ≥ 8.
- T2: dari item 1–8 + demografi, prediksi item 9 ≥ 1.

Bandingkan setiap arm dengan TRTR (sumber → evaluasi) dan dengan Mendeley v3/v4. Laporkan AUC (CI bootstrap), slope dan intercept kalibrasi.

**Transparansi KG** (khusus framing KG): untuk A7, simpan fakta yang diambil per item sehingga setiap jawaban bisa ditelusuri ke node dan edge sumbernya. Laporkan rata-rata jumlah fakta per item dan porsi per lapisan.

**Statistik:** CI bootstrap; selisih berpasangan antar-arm; koreksi Holm untuk H3–H6; variansi antar-replikasi dilaporkan; **pra-registrasi di OSF setelah pilot**, termasuk aturan pemilihan α.

## 10. Protokol

- Kata-kata item PHQ-9 standar. Mode generasi: JSON, satu retry untuk output tidak valid, semua penolakan dicatat. Mode forced choice: token berikutnya dibatasi ke "0"–"3".
- **Pilot:** n = 100 persona NHANES, backbone 7–8B, semua arm. Tujuannya memperbaiki prompt dan parser, mengukur throughput, memilih α di validasi sumber, lalu membekukan protokol.
- **Penuh:** n = 1.000 per sel × 3 populasi, 3 replikasi untuk backbone utama.
- Rilis di Zenodo, dengan peringatan bahwa data sintetis bukan untuk penggunaan klinis.

## 11. Etika

Tidak ada subjek manusia baru (data publik dan dide-identifikasi). Tidak ada prompt jailbreak. Forced choice adalah prosedur standar untuk model open-weight dan dilaporkan transparan. Adapter LoRA dirilis dengan lisensi yang membatasi penggunaan klinis.

## 12. Linimasa (mulai 2026-12-12)

| Minggu | Kegiatan |
|---|---|
| 1 | Loader dan persona untuk Inggris, Lithuania, Brasil, Bangladesh (2), dan Kenya; cek lisensi Inggris; pilot diagnosis n = 100 untuk 7 sampel utama dan Kenya; metrik flattening (CDP); pra-registrasi OSF. |
| 2 | Run penuh: diagnosis (3 model × 7 sampel) dan perbaikan (sampel kecil × 7 sampel). Perkiraan 3–4 hari GPU. |
| 3–6 | Penulisan dan preprint. |

## 13. Risiko

| Risiko | Mitigasi |
|---|---|
| Bersinggungan dengan Sun 2026 atau MedKGEval | Kutip eksplisit. Fokus pada titik injeksi KG, kurva α, dan transfer. Unggah preprint. |
| B4 sendiri mengalahkan semua arm LLM | Tetap temuan penting: "pengetahuan terstruktur cukup; LLM tidak menambah nilai di populasi sumber". Uji transfer menentukan apakah LLM berguna di luar itu. |
| A7/A8 gagal di transfer | Laporkan sebagai batas pendekatan; diskusikan KG yang dibangun dari sampel kecil populasi target sebagai kerja lanjutan. |
| Constrained decoding mendistorsi distribusi | Laporkan `digit_mass`; bandingkan A4F dengan A4 (generasi bebas). |
| Kode LOINC item belum terverifikasi | Verifikasi ke LOINC sebelum rilis; sampai saat itu ditandai di KG dan tidak dipakai dalam prompt. |
| LoRA menghafal data sumber | Jarak ke tetangga terdekat; evaluasi hanya pada siklus dan negara yang tidak dilatih. |
| GPU laptop 24 GB, proses terputus | Generasi resumable; LoRA menyimpan adapter per epoch. |

## 14. Target jurnal

Hanya jurnal subscription/hybrid (lewat jalur non-OA) atau diamond OA:
- **Utama: *Behavior Research Methods*** (Springer). Responden simulasi adalah isu metode riset perilaku, dan templatenya `sn-jnl`, sama dengan naskah sekarang.
- **Alternatif:** *Journal of Affective Disorders* (Elsevier) atau *Social Psychiatry and Psychiatric Epidemiology* (Springer) untuk sudut kesehatan mental global; *Journal of Biomedical Informatics* bila bagian perbaikan ditonjolkan.
- **Diamond OA:** *Meta-Psychology* atau *DMLR*.
- Dihindari karena gold OA dengan APC: *npj Digital Medicine*, *JMIR Mental Health*.

## 15. Catatan implementasi (2026-12-11)

**Kode**
- `phqaudit/llm/`: `personas.py`, `prompts.py`, `parse.py`, `providers.py`, `samples.py`, `forced.py` (forced choice, `fuse` untuk A8, `context_fn` untuk A7).
- `phqaudit/kg/`: `build.py` (5 lapisan, ekspor JSON-LD/Turtle), `retrieve.py` (`context_for` untuk A3–A5, `sequential_facts` untuk A7, `kg_prior` untuk A8), `rag.py` (A2).
- `phqaudit/sequential.py`: tabel P(item j | jumlah sebelumnya) dengan pita jumlah 0, 1–2, 3–5, 6–9, 10+ dan n minimum 30 per sel (fallback ke pita terdekat). Dipakai bersama oleh A7, A8 dan B4.
- `phqaudit/baselines.py` (B0, B1, B2, B4) dan `phqaudit/distance.py`.
- Skrip: `06_build_kg.py`, `07_generate.py` (arm Ollama), `08_evaluate_synthetic.py`, `09_tstr.py`, `10_train_lora.py`, `11_generate_forced.py` (`--arms A1F A4F A7 A8 --alphas 0.25 0.5 0.75`; A6 dijalankan sendiri dengan `--adapter`).
- Test: 34 test di `tests/`, semuanya lulus, termasuk lapisan KG baru, ekspor Turtle dengan ID strata, tabel sekuensial, B4, dan fusi.

**Keputusan teknis**
- **Persona** diambil ulang dari baris demografi nyata populasi target (usia, jenis kelamin, tidur; tahun studi untuk Meksiko/Bangladesh). Jawaban item tidak pernah dipakai. Persona NHANES tidak disebut "mahasiswa".
- **A2**: teks DSM-5 berhak cipta, jadi korpusnya parafrase pengetahuan yang sama dengan A3 ditambah 4 paragraf pengecoh (`bge-m3`, top-4). A2 dan A3 hanya berbeda format.
- **A5**: identitas item dipermutasi dengan derangement tetap, dan urutan pita diacak.
- **KG baru tidak mengubah konteks A3–A5**: dicek untuk 100 persona pilot (identik), jadi hasil pilot A3–A5 tetap berlaku.
- **Penolakan**: Llama-3.1-8B menolak sebagian besar persona A1 tanpa konteks (pesan hotline). Request tidak valid diulang sekali dengan seed baru. Evaluasi melaporkan `invalid_first_attempt` dan `invalid_after_retry`.
- **A0**: batas token awal (200) memotong output batch sehingga 0 baris terbaca. `num_predict` sekarang 80 × baris + 200, dan parser menyelamatkan baris lengkap dari JSON terpotong. Pilot A0 perlu diulang.
- **LoRA**: Qwen2.5-7B-Instruct, NHANES 2005–2016 (n = 5.036, split 90/10), r = 16 di semua proyeksi, lr 2e-4, 2 epoch, bf16, loss hanya pada token jawaban. Adapter disimpan per epoch.
- **`calibration_stats`**: Newton diganti `brentq` berbatas; hasil identik bila Newton konvergen.
- **Belum dibangun**: CFA WLSMV, B3 (CTGAN), log fakta A7 per jawaban untuk metrik transparansi.

**Hasil pilot awal** (n = 100 NHANES, arm Ollama, sebelum A0 diulang):

| Sampel | C2ST | Catatan |
|---|---|---|
| NHANES sumber lawan evaluasi | 0,57 | Rujukan data nyata |
| B1 copula | 0,57 | rasio variasi 1,07 |
| Arm LLM A1–A5 | 0,74–1,00 | rasio variasi 1,3 sampai ∞ |

Arm KG statis (A3/A4) menaikkan rerata total ke 8–9 (nyata 4,7). Llama A4 punya similaritas korelasi residual terbaik di antara arm LLM (0,71). Beberapa sampel punya item konstan (q8 Qwen, q9 Llama A1). Ini mendukung H1 dan H3, dan menjadi motivasi A7/A8.

**Pilot forced choice (2026-12-12, Qwen2.5-7B, n = 100 NHANES):**

| Sampel | C2ST | Rerata total | Item 9 ≥ 1 |
|---|---|---|---|
| A6 LoRA | 0,52 | 3,4 | 2% |
| B1 copula / B4 | 0,57 / 0,59 | 3,1 / 3,0 | 3% / 1% |
| A8 α = 0,25 | 0,67 | 3,5 | 2% |
| A7b (tabel netral) | 0,88 | 6,4 | 25% |
| A1F | 0,91 | 5,7 | 1% |
| A4F, A7 | 0,98 | 8,5, 10,6 | 1%, 91% |

Data nyata: rerata total 4,7, item 9 ≥ 1 pada 9%.

- **A7 vs A7b**: menghapus kata gejala dan jawaban yang diulang menurunkan endorsement item 9 dari 91% ke 25%. Meski begitu, A7b tetap mengabaikan sebagian angka di konteks (tabel menyebut ~10%).
- **Pemilihan α** (siklus I, n = 200, KG dari D–H; diulang setelah bug persona validasi diperbaiki):

  | α | 0 (B4) | 0,05 | 0,1 | 0,25 | 0,5 | 0,75 | 1 (A1F) |
  |---|---|---|---|---|---|---|---|
  | C2ST | 0,57 | 0,52 | 0,60 | 0,71 | 0,81 | 0,89 | 0,92 |

  α terpilih tetap 0,05. Selisihnya dengan B4 berasal dari satu replikasi, jadi di populasi sumber LLM hampir tidak menambah nilai.

**Pilot transfer (2026-12-12, n = 100 per populasi, KG dan semua baseline dari NHANES):**

| Sampel | Meksiko C2ST | Bangladesh C2ST |
|---|---|---|
| B4 (KG tanpa LLM) | 0,84 | 0,94 |
| B1 copula | 0,77 | 0,93 |
| A6 LoRA | 0,78 | 0,93 |
| **A8 α = 0,05** | **0,68** | **0,91** |
| A8 α = 0,1 | 0,72 | 0,92 |
| A1F | 1,00 | 1,00 |
| A7b | 1,00 | 0,98 |
| NHANES nyata sebagai generator | 0,81 | 0,94 |

Data nyata: Meksiko rerata total 7,2, item 9 ≥ 1 pada 9%; Bangladesh 14,4 dan 62%.

- **Meksiko**: A8 paling baik di antara generator berbasis NHANES. Ini mungkin kebetulan: tingkat LLM hampir sama di semua populasi dan kebetulan dekat dengan Meksiko. Perlu diulang di sampel lain sebelum ditafsirkan.
- **Bangladesh**: semua generator gagal, karena pergeseran distribusinya terlalu besar untuk prior KG dari AS. Ini memotivasi eksperimen tambahan: lapisan populasi KG dibangun dari sampel kecil populasi target.
- **A7b** menghasilkan rerata ~14–16 di kedua negara. Kecocokannya dengan marginal Bangladesh adalah kebetulan, karena pola yang sama muncul di Meksiko (rerata nyata 7,2).

## 16. Daftar pustaka kerja

Yang ditandai "preprint" belum ditinjau sejawat. Venue, penulis dan angka perlu diverifikasi ke teks lengkap sebelum dikutip. MDKG (*Nature Communications*) tidak dikutip karena tidak bisa diverifikasi.

**LLM sebagai responden**
1. Argyle LP, et al. Out of one, many: Using language models to simulate human samples. *Political Analysis* 2023;31(3):337–351. arXiv 2209.06899
2. Bisbee J, et al. Synthetic replacements for human survey data? The perils of large language models. *Political Analysis* 2024;32:401–416. doi:10.1017/pan.2024.5
3. Dominguez-Olmedo R, Hardt M, Mendler-Dünner C. Questioning the survey responses of large language models. NeurIPS 2024. arXiv 2306.07951
4. Wang A, Morgenstern J, Dickerson JP. Large language models that replace human participants can harmfully misportray and flatten identity groups. arXiv 2402.01908 (cek venue)
5. Suh JJ, et al. Language model fine-tuning on scaled survey data for predicting distributions of public opinions. ACL 2025.
6. Lukauskas M, Šarkauskaitė V. Plausible but not valid: A psychometric audit of LLMs as synthetic survey respondents. arXiv 2608.14606 (preprint)
7. Milano N, Marocco D. Beyond persona prompting: Latent-conditioned language models as psychometrically valid synthetic respondents. arXiv 2611.35882 (preprint)

**LLM dan kesehatan mental**

8. Sun W, et al. The average patient: Do simulated psychiatric patients answer like real people? arXiv 2611.11679 (preprint)
9. Villarreal-Zegarra D, Bellido-Boza L. Generation of synthetic data in health surveys using large language models. medRxiv 2026 (preprint)
10. Jakobsen A, et al. Knowledge-guided retrieval-augmented generation for zero-shot psychiatric data. arXiv 2603.25186 (preprint)
11. GenPT: Beyond self-report for reliable LLM psychometrics via generative elicitation. arXiv 2606.00860 (preprint; cek penulis)
12. Risk and refusal: Mechanisms of LLM responses to suicidal ideation. arXiv 2610.22715 (preprint; cek penulis)

**KG dan LLM**

13. Pan S, Luo L, Wang Y, Chen C, Wang J, Wu X. Unifying large language models and knowledge graphs: A roadmap. *IEEE TKDE* 2024;36(7):3580–3599. arXiv 2306.08302
14. Sun J, et al. Think-on-Graph: Deep and responsible reasoning of large language model on knowledge graph. ICLR 2024. arXiv 2307.07697
15. Edge D, et al. From local to global: A graph RAG approach to query-focused summarization. arXiv 2404.16130
16. Li K, et al. Decoding on graphs: Faithful and sound reasoning on knowledge graphs through generation of well-formed chains. ACL 2025. (cek penulis)
17. Fan C, et al. On giant's shoulders: Effortless weak to strong by dynamic logits fusion. NeurIPS 2024. arXiv 2406.15480
18. Hinton GE. Training products of experts by minimizing contrastive divergence. *Neural Computation* 2002;14(8):1771–1800.
19. Geng S, Josifoski M, Peyrard M, West R. Grammar-constrained decoding for structured NLP tasks without finetuning. EMNLP 2023. arXiv 2305.13971
20. Park K, Wang J, Berg-Kirkpatrick T, Polikarpova N, D'Antoni L. Grammar-aligned decoding. NeurIPS 2024. arXiv 2405.21047
21. Capstick A, Krishnan RG, Barnaghi P. AutoElicit: Using large language models for expert prior elicitation in predictive modelling. ICML 2025. arXiv 2411.17284
22. MedKGEval. arXiv 2510.12224 (preprint; cek penulis dan judul lengkap)
23. Clinical knowledge graph construction with multiple LLMs. arXiv 2601.01844 (preprint; cek penulis dan judul lengkap)

**Pengetahuan dan data sintetis**

24. Karpatne A, et al. Theory-guided data science: A new paradigm for scientific discovery from data. *IEEE TKDE* 2017;29(10):2318–2331. arXiv 1612.08544
25. Karpatne A, Jia X, Kumar V. Knowledge-guided machine learning: Current trends and future prospects. arXiv 2403.15989 (2024)
26. Borisov V, Seßler K, Leemann T, Pawelczyk M, Kasneci G. Language models are realistic tabular data generators. ICLR 2023. arXiv 2210.06280
27. Zhang J, Cormode G, Procopiuc CM, Srivastava D, Xiao X. PrivBayes: Private data release via Bayesian networks. *ACM TODS* 2017.
28. Ping H, Stoyanovich J, Howe B. DataSynthesizer: Privacy-preserving synthetic datasets. SSDBM 2017.

**PHQ-9, jaringan gejala, ontologi**

29. Kroenke K, Spitzer RL, Williams JBW. The PHQ-9. *J Gen Intern Med* 2001. (sudah di references.bib)
30. Samejima F. Estimation of latent ability using a response pattern of graded scores. *Psychometrika Monograph* 1969;17.
31. Park SC, et al. 2022. Network analysis of PHQ-9 items, sampel Korea n = 8.741. (cek judul dan jurnal)
32. Núñez D, et al. 2024. Jaringan gejala PHQ-9. *European Psychiatry*. (cek judul lengkap)
33. Schriml LM, et al. The Human Disease Ontology 2022 update. *Nucleic Acids Research* 2022;50(D1):D1255–D1261.
34. LOINC: Patient Health Questionnaire 9 item (PHQ-9) panel, 44249-1. Regenstrief Institute.

**Evaluasi dan leakage**

35. Esteban C, Hyland SL, Rätsch G. Real-valued (medical) time series generation with recurrent conditional GANs. arXiv 1706.02633 (TSTR)
36. Lopez-Paz D, Oquab M. Revisiting classifier two-sample tests. ICLR 2017.
37. Critical challenges and guidelines in evaluating synthetic tabular data: A systematic review. arXiv 2504.18544
38. Kapoor S, Narayanan A. Leakage and the reproducibility crisis in machine-learning-based science. *Patterns* 2023. (sudah di references.bib)

**Kesesuaian budaya, flattening, dan data sedikit** (ditambahkan di draf 4)

39. Cultural divergence preservation: Diagnosing flattening and caricature in LLM-simulated survey populations. arXiv 2609.29928 (preprint; cek penulis)
40. Simulated responses from large language models are weak proxies for human economic preferences across 74 countries. *Nature Human Behaviour* 2026. https://www.nature.com/articles/s41562-026-02611-4 (cek penulis)
41. AlKhamissi B, et al. Investigating cultural alignment of large language models. ACL 2024. arXiv 2402.13231
42. Matching-LLM: Historically anchored synthetic prediction of public opinion and elections. arXiv 2411.01582 (cek penulis)
43. Meister N, Guestrin C, Hashimoto T. Benchmarking distributional alignment of large language models. NAACL 2025. arXiv 2411.05403
44. Instruction-tuned language models cannot sample from distributions they can describe. arXiv 2607.25292 (preprint; cek penulis)
45. Seedat N, Huynh N, van Breugel B, van der Schaar M. Curated LLM: Synergy of LLMs and data curation for tabular augmentation in low-data regimes. ICML 2024 (PMLR 235:44060–44092).
46. Studi simulasi copula, synthpop, CTGAN, TVAE, dan tabula. *JMIR AI* 2025;e65729. (cek judul dan penulis)
47. Studi komparatif generator data sintetis pada dataset kesehatan kecil. *JMIR* 2026;e88678. (cek judul dan penulis)
48. Valid survey simulations with limited human data. arXiv 2510.11408; ACL 2026. (cek penulis)
49. Ludwig J, et al. Panduan metode LLM untuk ilmu sosial. NBER Summer Institute 2026. (cek judul)
50. Measurement invariance of the PHQ-9 and GAD-7 across four European countries during the COVID-19 pandemic. PMC8886334. (cek penulis)
51. Depressive symptoms among medical students: comparing three measures in nine countries. PubMed 42863429. (cek penulis)

**Pesaing terdekat** (ditambahkan di draf 5)

59. Keough P. Plausible patients, impossible populations: Auditing epidemiological fidelity in large language model mental health simulations. arXiv 2604.17359 (preprint)
60. Shen Q, Han Y. The reliability illusion in synthetic patients: Psychometric misalignment of open-weight LLMs on PHQ-9 and GAD-7. CLPsych 2026:88–99.
61. Wang C. Silicon sampling answers with country-level assumptions, not individual attitudes: Cross-national evidence from the European Social Survey. arXiv 2609.16395 (preprint)
62. Pataranutaporn P, Powdthavee N, Archiwaranguprok C, Maes P. Simulating human well-being with large language models: Systematic validation and misestimation across 64,000 individuals from 64 countries. *PNAS* 2025;122(48):e2519394122.
63. Huang C, Wu Y, Wang K. How many human survey respondents is a large language model worth? An uncertainty quantification perspective. arXiv 2502.17773
64. Bang G, Kim D, Seo J, Min M. What is a simulated respondent worth? Stretching survey budgets with language models. arXiv 2611.38214 (preprint)
65. Kim H. Partial pooling beats synthetic respondents as estimators, not as covariates: A preregistered small-sample tournament. arXiv 2611.14526 (preprint)
66. Choi EC, et al. Beyond the mean: Three-axis fidelity for aligning LLM-based survey simulators from small pilot data. arXiv 2606.28963 (preprint)

**Dataset**

52. Akram U, et al. Prevalence of anxiety, depression, mania, insomnia, stress, suicidal ideation, psychotic experiences, & loneliness in UK university students. *Scientific Data* 2023. doi:10.1038/s41597-023-02520-5. Data: figshare 24052236.
53. Validity and reliability of the Patient Health Questionnaire scale (PHQ-9) among university students of Bangladesh. *PLOS ONE* 2022. doi:10.1371/journal.pone.0269634 (cek penulis)
54. Validation of the patient health questionnaire-9 and the generalized anxiety disorder-7 in Lithuanian student sample. *PLOS ONE* 2022. doi:10.1371/journal.pone.0263027 (cek penulis)
55. Instituto Brasileiro de Geografia e Estatística (IBGE). Pesquisa Nacional de Saúde 2019, microdados (versi 2022-05-25).
56. Dataset studi PrEP pada perempuan muda di Kenya barat. Dryad. doi:10.5061/dryad.6q573n6b9 (cek judul dan penulis)
57. López Tavera L, García A. PHQ-9, GAD-7 and Epworth Sleepiness Scale scores of Mexican medical students. figshare. doi:10.6084/m9.figshare.1305817
58. Syeed et al. Dataset kesehatan mental mahasiswa Bangladesh. figshare. doi:10.6084/m9.figshare.25771164
