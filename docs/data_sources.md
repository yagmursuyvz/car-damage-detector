# Veri Kaynakları ve Hazırlık

## Gerçek görseller
- Kaynak: CarDD (Car Damage Detection), https://cardd-ustc.github.io
- Lisans: Araştırma amaçlı kullanım. Yazarlardan e-posta ile izin alındı. Üçüncü kişilere dağıtılamaz.
- Atıf: Wang ve ark., CarDD: A New Dataset for Vision-based Car Damage Detection, IEEE Transactions on Intelligent Transportation Systems, 2023.
- Kullanılan: 600 görsel (300 development, 300 final_test, birbirinden farklı).

## Yapay zeka görselleri
- Üreticiler: Gemini ve ChatGPT (yarı yarıya).
- Development: 296 görsel (148 Gemini + 148 ChatGPT), final_test: 298 görsel (148 Gemini + 150 ChatGPT).
- Üretim komutları (prompt) ayrıca tutulacak.

## Hazırlık adımları (scripts/prepare_data.py)
1. Kenarlardan %8 kırpma (köşedeki logo ve filigranları azaltmak için, her iki sınıfa aynı şekilde).
2. Ortadan kare kırpma ve 224x224 yeniden boyutlandırma.
3. JPEG (kalite 95) olarak kaydetme. Gerçek ve yapay zeka görselleri aynı biçimde.
4. Benzer görseller (algısal özet farkı 3 ve altı) aynı bölmeye konur, böylece biri eğitimde diğeri testte olmaz.
5. Bölme: development 60/20/20 (rastgele tohum 42), üretici dengeli. final_test ayrı tutulur ve ayar yapmak için kullanılmaz.
6. Her görselin kaydı data/metadata.csv içinde tutulur (set, sınıf, üretici, bölme, orijinal ad).

## Sayılar
| Bölme | Gerçek | Yapay zeka |
|---|---|---|
| train | 180 | 176 |
| val | 60 | 60 |
| test | 60 | 60 |
| final_test | 300 | 298 |

## Bilinen sınırlılıklar
- Gerçek sınıfın tamamı tek kaynaktan (CarDD).
- Yapay zeka sınıfı iki üreticiden, küçük bir set.
- Küçük veri seti: test sonuçları kesin değil, yön gösterir.
- Bazı yapay zeka görselleri aynı serinin benzer varyasyonları.
- Görsellerde plaka ya da yüz bulunabilir, kişisel veri açısından dikkat gerekir.
