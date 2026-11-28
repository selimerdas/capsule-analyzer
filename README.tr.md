# capsule-analyzer (Türkçe)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24624997.svg)](https://doi.org/10.5281/zenodo.24624997)

**Milimetrik kağıt üzerinde fotoğraflanmış kapsüllerin/boncukların boyut ve küresellik analizi.**

[English](README.md)

`capsule-analyzer`, sıradan milimetrik kağıt üzerinde çekilmiş bir fotoğraftaki her kapsülü (ör. ekstrüzyon-damlatma ile üretilmiş Ca-alginat boncuklar) ölçer:

- **Ölçek:** kağıttan otomatik bulunur.
- **Değen kapsüller:** algoritmayla birbirinden ayrılır.
- **Parametreler:** enkapsülasyon literatüründe kullanılan boyut ve şekil parametreleri, **küresellik faktörü (SF)** dahil, raporlanır.
- **Çalışma modu:** formülasyonlar **parti ortalamaları** üzerinden ANOVA ve Tukey HSD ile karşılaştırılır. Böylece aynı partideki kapsülleri bağımsız tekrar sayma hatası (sahte tekrar) önlenir.

![örnek](docs/example_overlay.png)

*Solda: sentetik test görüntüsü. Sağda: algılanan kapsüller. Mavi numaralar izole kapsülleri, kırmızılar başka bir kapsüle değen ve sınırı algoritmayla kesilen kapsülleri gösterir.*

## Kurulum

Python 3.9 veya üzeri gerekir.

```bash
pip install "capsule-analyzer[app] @ git+https://github.com/selimerdas/capsule-analyzer"
```

## Kullanım

### Tarayıcı arayüzü (önerilen)

```bash
capsule-analyzer app
# Windows'ta komut bulunamazsa (Scripts klasörü PATH'te değilse):
python -m capsule_analyzer app
```

Açılan sayfada sırasıyla:

1. Fotoğrafları yükleyin.
2. Her fotoğrafın **grup** (formülasyon) ve **parti** (bağımsız üretim tekrarı) bilgisini kontrol edin ya da düzeltin.
3. **Analiz et** düğmesine basın.
4. Kontur görüntülerini kontrol edin. Hatalı algılanan bir kapsül varsa numarasını yazarak dışlayın.
5. Excel ya da zip olarak sonuçları indirin.

Arayüz Türkçe ve İngilizce kullanılabilir.

### Komut satırı (klasördeki tüm fotoğraflar)

Dosyaları `GRUP_PARTI_herhangi.jpg` biçiminde adlandırın (ör. `ALG2_B1_foto1.jpg`). Ardından:

```bash
capsule-analyzer analyze fotograflar/ -o sonuclar/
```

Çıktılar:

- `results.xlsx`: fotoğraf, kapsül, parti, grup özeti, Tukey ve Yöntem sayfaları
- `capsules.csv`: her kapsül için bir satır
- `statistics.txt`: ANOVA/Tukey raporu
- `overlays/`: numaralı kontur görüntüleri
- `distributions.png`: gruplara göre çap ve SF dağılımları

Seçenekler:

- `--px-per-mm 25.3`: ölçeği elle verir.
- `--sf-threshold 0.07`: küresellik eşiğini değiştirir.
- `--min-diameter` ve `--max-diameter`: mm cinsinden boyut sınırları.
- `--keep-edge`: kenardan kesilen kapsülleri de ölçer.

Kendi fotoğrafınız olmadan denemek için `capsule-analyzer demo -o demo` komutuyla sentetik örnek görüntüler oluşturabilirsiniz.

## Parametreler

| parametre | formül | not |
|---|---|---|
| eşdeğer çap | d = √(4A/π) | ana boyut ölçüsü |
| küresellik faktörü | SF = (d_max − d_⊥)/(d_max + d_⊥) | 0 = küre; SF < 0.05 küresel (Chan ve ark., 2009); sıvı çekirdekli kapsüllerde 0.07 (Lee ve ark., 2015) |
| küresellik (%) | 100 (1 − SF) | Demircan ve ark. (2025) bu formu kullanır |
| en-boy oranı | Feret_max / Feret_min | |
| dairesellik | 4πA/P² | çözünürlüğe bağlıdır; Yöntem sayfasında sınır değeri verilir |
| solidity | A / A_konveks | girinti veya kuyruk varsa düşer |
| span | (D90 − D10)/D50 | dağılım genişliği |

## Doğruluk

Gerçek değerleri bilinen sentetik görüntülerle (her çözünürlükte 215 kapsül) test edilmiştir:

| px/mm | kapsül çapı (piksel) | ölçek hatası | çap hatası | SF hatası (izole, ortalama mutlak) |
|---:|---:|---|---|---|
| 8 | 32 | ≤ %0.02 | +%2.2 ± 1.8 | 0.024 |
| 12.5 | 50 | ≤ %0.01 | +%0.7 ± 0.7 | 0.012 |
| 25 | 100 | ≤ %0.01 | −%0.2 ± 0.3 | 0.005 |

Her çözünürlükte kapsüllerin tamamı bulunmuştur. Bu sonuçlara göre öneri, kapsül çapı başına **en az 50, tercihen 100 piksel** sağlamaktır. Bunun için orijinal fotoğraf dosyasını kullanın; WhatsApp gibi uygulamalarla gönderilen fotoğraflar sıkıştırılır.

## Fotoğraf çekimi

- Kamerayı tripodla kağıda dik sabitleyin. Flaş, HDR ve dijital zoom kullanmayın.
- Dağınık ya da alttan aydınlatma kullanın; kapsüllerin yüzey suyunu alın.
- Kapsülleri birbirine ve görüntü kenarına değmeyecek şekilde yerleştirin.
- Ölçek referansını kapsüllerle aynı yüksekliğe koyun.
- Her formülasyondan en az 3 bağımsız parti üretin ve her partiden en az 50 izole kapsül ölçün.

## Atıf

Bu yazılımı kullanırsanız lütfen şu şekilde kaynak gösterin:

> Erdaş, S. (2026). *capsule-analyzer: size and sphericity analysis of capsules photographed on graph paper* (Version 0.1.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24624997

GitHub sayfasındaki **Cite this repository** düğmesi aynı kaynağı APA ve BibTeX biçiminde verir. Yöntem kaynakları için İngilizce [README](README.md) dosyasına bakın.
