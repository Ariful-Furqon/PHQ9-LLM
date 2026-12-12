# Desain Eksperimen: Knowledge Graph sebagai Prior Populasi untuk Responden PHQ-9 Simulasi LLM

Status: draf 3 (2026-12-11). Perubahan dari draf 2: KG menjadi poin utama paper, ada arm baru A7 (retrieval sekuensial) dan A8 (fusi product-of-experts), baseline B4, dan uji transfer lintas populasi sebagai uji kunci.
Keputusan yang sudah diambil: hanya LLM open-weight; audit naskah lama dilebur menjadi studi motivasi singkat.

## 1. Judul kerja dan ide utama

**Judul kerja:** *Knowledge graphs as population priors for LLM-simulated questionnaire respondents: where to inject knowledge, and what the language model adds*

Alternatif yang lebih spesifik: *Grounding LLM-simulated PHQ-9 respondents in a psychometric knowledge graph*.

**Masalah.** LLM yang diminta menjawab PHQ-9 sebagai pasien simulasi menghasilkan respons yang terlalu seragam: hampir tidak pernah menjawab "not at all", mengendors semua item, dan variasinya 3–8 kali lebih kecil daripada data nyata (Sun et al. 2026). Pilot kami mereplikasi pola ini. Data seperti itu tetap beredar sebagai dataset "sintetis" (Studi 1).

**Ide.** Pengetahuan populasi disimpan di luar LLM, dalam bentuk KG yang bisa diaudit, diberi versi, dan diganti. KG ini punya tiga lapisan:
1. **ontologi** (item → kriteria DSM-5, DOID, LOINC),
2. **psikometrik** (parameter GRM per item, jaringan korelasi parsial antar-gejala), dan
3. **populasi** (strata jenis kelamin × usia × tidur, dan tabel bersyarat P(item j | jumlah jawaban sebelumnya)).

Paper ini membandingkan **tiga titik injeksi** pengetahuan KG ke LLM pada backbone yang sama:

| Titik injeksi | Arm | Cara kerja | Analog di literatur KG–LLM |
|---|---|---|---|
| Prompt, statis | A3, A4 (A4F) | Subgraf yang cocok dengan persona diserialisasi sekali, sebelum semua item. | KG-enhanced prompting (Pan et al. 2024) |
| Retrieval, dinamis | **A7** | Sebelum setiap item, fakta diambil ulang berdasarkan persona **dan jawaban sebelumnya**: strata, tabel bersyarat, tetangga di jaringan gejala. | Think-on-Graph, GraphRAG |
| Decoding | **A8** | Distribusi jawaban LLM digabung dengan prior KG: p ∝ p_LLM^α · p_KG^(1−α). | Logit/PoE fusion (Hinton 2002; Fan et al. 2024), decoding on graphs |

**Pertanyaan kuncinya: apa yang ditambahkan LLM di atas KG?** Untuk menjawabnya, KG yang sama juga dipakai tanpa LLM sebagai baseline **B4** (rantai jumlah parsial). Pada A8, α = 0 identik dengan B4 dan α = 1 identik dengan A1F (LLM saja), jadi kurva α menunjukkan kontribusi masing-masing. **Uji transfer** menjadi uji kunci: KG dibangun dari NHANES (AS), lalu dievaluasi pada mahasiswa Meksiko dan Bangladesh. Di sana tabel KG bisa salah, dan LLM, yang tahu konteks negara dari persona, berpeluang menambah nilai.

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
| **Sun et al. 2026, "The Average Patient"** (arXiv 2611.11679, preprint) | **Pesaing terdekat.** 17 LLM menjawab PHQ-9, dibandingkan dengan NHANES (N = 41.714). Pada total skor yang sama, model hampir tidak pernah menjawab "not at all" dan mengendors item 1–8 pada 99–100% respons. Variasinya 3–8,6× lebih kecil dan AUC separabilitas 0,68–0,86. Model prediksi item 9 yang dilatih pada pasien simulasi punya calibration slope 0,17–0,27. Baseline: GRM. | Hanya mendiagnosis masalah. **Tidak ada perbaikan berbasis pengetahuan** (KG, decoding, fine-tuning), dan tidak ada uji transfer. |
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

### 2.7 Posisi kebaruan

Sejauh penelusuran ini, belum ada studi yang:
1. memakai **KG terstruktur sebagai prior populasi** untuk responden kuesioner simulasi LLM;
2. membandingkan **titik injeksi** KG (prompt statis, retrieval dinamis per item, decoding) pada backbone dan KG yang sama;
3. **mengisolasi kontribusi LLM** dengan baseline yang memakai KG yang sama tanpa LLM (B4), plus kurva α di antara keduanya;
4. menguji **transfer** KG ke populasi yang tidak dipakai membangunnya;
5. menilai hasilnya dengan **rasio item 9 kondisional**, **TSTR + kalibrasi**, dan **baseline statistik** (copula, GRM) dengan data sumber yang sama.

**Risiko kebaruan:**
- Sun et al. 2026 sudah menunjukkan masalahnya. Paper ini harus mengutipnya secara eksplisit dan diposisikan sebagai solusi berbasis pengetahuan, bukan penemu masalah.
- MedKGEval memakai KG untuk pasien simulasi, tetapi untuk dialog. Bedanya perlu dijelaskan.
- Bidang ini cepat berubah, jadi preprint diunggah saat submit.

## 3. Pertanyaan riset dan hipotesis

| RQ | Pertanyaan | Hipotesis | Dasar |
|---|---|---|---|
| RQ1 | Apakah LLM saja (A1, A1F) mereplikasi pola terlalu seragam pada model open-weight? | H1: laju "not at all" lebih rendah, endorse-semua lebih tinggi, dan rasio variasi > 1 dibanding data nyata. | Sun 2026; Bisbee 2024 |
| RQ2 | Bagaimana item 9 terdistorsi? | H2: supresi (penolakan, missing) pada mode generasi bebas, atau endorsement berlebih pada mode forced choice. Rasio kondisionalnya di luar rentang 10 sampel nyata. | Villarreal-Zegarra 2026; GenPT; naskah audit |
| RQ3 | Apakah KG statis di prompt membantu, dan apakah struktur lebih baik dari teks? | H3: A4/A4F memperbaiki marginal tetapi tidak struktur dependensi. A5 (KG acak) tidak membantu. A3 ≈ A2. | Jakobsen 2026; Lukauskas 2026 |
| RQ4 | Apakah retrieval dinamis per item (A7) lebih baik dari KG statis? | H4: A7 lebih dekat ke data nyata daripada A4F pada rasio item 9 kondisional dan similaritas korelasi residual. | Think-on-Graph |
| RQ5 | Apa yang ditambahkan LLM di atas KG? | H5: di populasi sumber, B4 (α = 0) setara atau lebih baik dari A8 pada fidelitas, karena tabelnya diestimasi dari populasi itu. Ada α ∈ (0, 1) yang lebih baik dari A1F (α = 1). | PoE; Fan 2024 |
| RQ6 | Apakah keunggulan itu bertahan di populasi lain? | H6: pada Meksiko dan Bangladesh, A8 dengan α terpilih lebih baik dari B4, karena LLM menyesuaikan jawaban ke konteks persona yang tidak ada di tabel KG. Hasil null tetap dilaporkan. | Argyle 2023; Wang et al. |
| RQ7 | Bagaimana KG (simbolik) dibanding LoRA (parametrik) dan copula (statistik)? | H7: A6 dan B1 paling dekat ke data nyata di populasi sumber. KG unggul pada transparansi (fakta bisa ditelusuri) dan transfer. | Milano & Marocco 2026; Suh 2025; Lukauskas 2026 |
| RQ8 | Apakah data yang dihasilkan berguna? | H8: AUC TSTR arm LLM-saja di bawah TRTR dan slope kalibrasinya jauh dari 1. A7/A8 mendekati B4/B1. | Sun 2026 |

**α untuk A8 dipilih sebelum melihat data evaluasi**:
- Siklus I (2015–2016, n = 720) disisihkan untuk validasi.
- KG khusus untuk pemilihan ini (`results/kg_dev`) dibangun hanya dari siklus D–H (n = 4.316).
- A1F dan A8 dijalankan dengan persona siklus I (`NHANES-val`), lalu `12_select_alpha.py` memilih α dengan C2ST terendah. B4 (α = 0) di-fit dari D–H.
- Setelah α dibekukan, KG final dibangun ulang dari D–I.

Grid α = {0, 0,05, 0,1, 0,25, 0,5, 0,75, 1} dilaporkan lengkap sebagai kurva; α terpilih adalah analisis konfirmatori.

### Eksperimen tambahan: KG dari sampel kecil populasi target (ditambahkan setelah pilot transfer)

**Motivasi.** Pada pilot transfer, KG dari NHANES gagal untuk Bangladesh (rerata total nyata 14,4 lawan ~3 di NHANES). Kasus pemakaian yang realistis adalah peneliti yang hanya punya sampel kecil dari populasinya sendiri.

**RQ9.** Berapa ukuran sampel target yang dibutuhkan, dan apakah LLM membantu ketika tabel KG dibangun dari sampel kecil?
- **H9:** pada n kecil (50–100), A8 dengan KG dari sampel target lebih baik dari copula dan B4 yang di-fit dari sampel yang sama, karena LLM menghaluskan tabel yang kasar. Keunggulan itu menyusut seiring n bertambah.

**Desain:**
- **Sampel kalibrasi:** n ∈ {50, 100, 200}, bertingkat (50 ⊂ 100 ⊂ 200), diambil acak dari sampel target. Evaluasi memakai sisa responden, yang sama untuk semua n. Seed berbeda dipakai sebagai replikasi.
- **Tabel KG sampel kecil:** sel dipakai bila berisi ≥ 5 responden, dengan shrinkage 10 pseudo-count ke arah marginal item.
- **Pembanding pada n yang sama:** baris kalibrasi yang di-resample, B1 copula, dan B4. Rujukan tanpa data target: B4 dan A8 dengan KG NHANES.
- **α:** kurva {0,05; 0,1; 0,25; 0,5} dilaporkan per n, karena tidak ada data validasi target terpisah pada n kecil.

**Literatur:** sejalan dengan kombinasi LLM dan sampel manusia kecil, misalnya *Valid Survey Simulations with Limited Human Data* (arXiv 2510.11408), fine-tuning + PPI (arXiv 2511.19486), dan Ludwig et al. (NBER). Bedanya, studi-studi itu mengoreksi estimasi agregat, sedangkan di sini yang dihasilkan adalah data tingkat responden.

**Implementasi:** `13_small_sample.py build|evaluate`; KG di `results/kg_cal/<populasi>_n<k>`.

## 4. Struktur paper (audit dilebur)

- **Studi 1 (motivasi, singkat):** dataset PHQ-9 publik yang mengaku sintetis gagal pada uji item 9 kondisional, dan label severity dari item bersifat tautologis. Satu tabel dan satu gambar, detail di lampiran.
- **Studi 2 (utama):** KG tiga lapisan dan tiga titik injeksi (Bagian 5–9).
- Rilis: toolkit `phqaudit`, KG (JSON-LD + Turtle, dengan hash), adapter LoRA, prompt, dan seluruh output mentah.

## 5. Data referensi

| Peran | Dataset | Catatan |
|---|---|---|
| **Sumber**: KG, LoRA, B0–B4 | NHANES 2005–2016 (siklus D–I), usia 18–25, n = 5.036 | Ada data tidur (`SLD010H`/`SLD012`). 10% disisihkan untuk validasi (memilih α). |
| **Evaluasi in-distribution** | NHANES 2017–2018 + 2021–2023 (J, L), usia 18–25, n = 1.238 | Siklus yang tidak dipakai membangun KG. |
| **Evaluasi transfer** | Mahasiswa Meksiko, Bangladesh | KG dan LoRA tidak pernah melihat data ini. |
| **Anchor negatif** | Mendeley v3, v4 (sintetis) | Dari Studi 1. |
| **Rentang "realistis"** | 10 sampel nyata dari naskah audit | Ambang ditetapkan sebelum melihat hasil. |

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

## 12. Linimasa (mulai 2026-12-11)

| Minggu | Kegiatan |
|---|---|
| 1 | LoRA selesai; pilot forced choice (A1F, A4F, A6, A7, A8) dan A0 ulang; pilih α; ukur throughput; pra-registrasi OSF. |
| 2 | Generasi penuh (± 3–4 hari GPU) dan evaluasi fidelitas, item 9, TSTR, transfer. |
| 3–7 | Penulisan: Studi 1 diringkas, metode KG, hasil, diskusi; preprint saat submit. |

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

Dengan KG sebagai poin utama, framingnya informatika kesehatan dan sistem berbasis pengetahuan:
- **Utama: *Journal of Biomedical Informatics*** (Elsevier, subscription/hybrid). Scope-nya metode informatika, termasuk KG dan LLM untuk data kesehatan.
- **Alternatif:** *Artificial Intelligence in Medicine* (Elsevier), atau *Knowledge-Based Systems* (Elsevier) bila kontribusi metodologis KG–LLM ditonjolkan.
- **Cadangan bila framing kembali ke psikometri:** *Behavior Research Methods* (Springer; template `sn-jnl` sama).
- **Diamond OA:** *DMLR* atau *Meta-Psychology*.

Catatan: JBI dan AIIM memakai template Elsevier, jadi naskah perlu dipindah dari `sn-jnl`.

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
- **Pemilihan α** (siklus I, n = 200, KG dari D–H):

  | α | 0 (B4) | 0,05 | 0,1 | 0,25 | 0,5 | 1 (A1F) |
  |---|---|---|---|---|---|---|
  | C2ST | 0,57 | 0,51 | 0,63 | 0,88 | 0,99 | 1,00 |

  α terpilih adalah 0,05. Selisihnya dengan B4 masih dalam rentang noise satu replikasi, jadi di populasi sumber LLM hampir tidak menambah nilai (H5). Uji transfer menjadi penentu.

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

- **Meksiko**: A8 jelas lebih baik dari semua generator berbasis NHANES, termasuk data NHANES nyata. Ini mendukung H6.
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
