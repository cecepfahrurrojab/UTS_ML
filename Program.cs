using System;
using System.Linq;
using System.IO;
using Microsoft.ML;
using Microsoft.ML.Data;

namespace HoaxDetector
{
    public class Program
    {
        static void Main(string[] args)
        {
            var mlContext = new MLContext(seed: 0);
            var dataPath = @"C:\Users\cecep\UTS_ML\turnbackhoax.csv";

            if (!File.Exists(dataPath))
            {
                Console.WriteLine($"❌ File tidak ditemukan di: {dataPath}");
                return;
            }

            Console.WriteLine($"📂 Membaca dataset dari: {dataPath}");

            // Deteksi separator
            var header = File.ReadLines(dataPath).FirstOrDefault();
            char separator = DetectSeparator(header);
            Console.WriteLine($"➡️ Separator terdeteksi: '{separator}'");

            // Load data mentah
            var rawData = mlContext.Data.LoadFromTextFile<RawData>(
                path: dataPath,
                hasHeader: true,
                separatorChar: separator);

            // Konversi ke format biner (label: true jika mengandung [SALAH])
            var dataEnum = mlContext.Data.CreateEnumerable<RawData>(rawData, reuseRowObject: false)
                .Where(d => !string.IsNullOrWhiteSpace(d.Title) && !string.IsNullOrWhiteSpace(d.Text))
                .Select(d => new BeritaData
                {
                    Text = $"{d.Title} {d.Text}",
                    Label = d.Title.Contains("[SALAH]", StringComparison.OrdinalIgnoreCase) ||
                            d.Title.Contains("[DISINFORMASI]", StringComparison.OrdinalIgnoreCase)
                })
                .ToList();

            if (dataEnum.Count == 0)
            {
                Console.WriteLine("❌ Tidak ada data valid yang bisa digunakan.");
                return;
            }

            var data = mlContext.Data.LoadFromEnumerable(dataEnum);

            // Split data
            var split = mlContext.Data.TrainTestSplit(data, testFraction: 0.2);

            // Pipeline
            var pipeline = mlContext.Transforms.Text.FeaturizeText("Features", nameof(BeritaData.Text))
                .Append(mlContext.BinaryClassification.Trainers.SdcaLogisticRegression());

            Console.WriteLine("\n⚙️ Melatih model...");
            var model = pipeline.Fit(split.TrainSet);

            // Evaluasi
            var predictions = model.Transform(split.TestSet);
            var metrics = mlContext.BinaryClassification.Evaluate(predictions, labelColumnName: "Label");

            Console.WriteLine("\n===== 📊 HASIL EVALUASI MODEL =====");
            Console.WriteLine($"Accuracy: {metrics.Accuracy:P2}");
            Console.WriteLine($"AUC: {metrics.AreaUnderRocCurve:P2}");
            Console.WriteLine($"F1 Score: {metrics.F1Score:P2}");

            // Simpan model
            mlContext.Model.Save(model, split.TrainSet.Schema, "model.zip");
            Console.WriteLine("💾 Model tersimpan sebagai model.zip");

            // Tes prediksi
            var predEngine = mlContext.Model.CreatePredictionEngine<BeritaData, BeritaPrediction>(model);
            var sample = new BeritaData
            {
                Text = "Minum bawang putih bisa sembuhkan kanker"
            };

            var result = predEngine.Predict(sample);

            var output = result == null
                ? "(tidak terdeteksi)"
                : (result.PredictedLabel ? "HOAX" : "FAKTA");

            Console.WriteLine($"\n===== 🔮 HASIL PREDIKSI =====");
            Console.WriteLine($"Teks: {sample.Text}");
            Console.WriteLine($"Prediksi: {output}");
            Console.WriteLine($"Skor: {result?.Score:F4}");
        }

        static char DetectSeparator(string header)
        {
            if (header.Contains(";")) return ';';
            if (header.Contains("\t")) return '\t';
            return ',';
        }
    }

    public class RawData
    {
        [LoadColumn(0)] public string Title { get; set; }
        [LoadColumn(1)] public string Text { get; set; }
        [LoadColumn(4)] public string Category { get; set; }
    }

    public class BeritaData
    {
        public string Text { get; set; }
        public bool Label { get; set; }
    }

    public class BeritaPrediction
    {
        [ColumnName("PredictedLabel")]
        public bool PredictedLabel { get; set; }

        public float Score { get; set; }
        public float Probability { get; set; }
    }
}
