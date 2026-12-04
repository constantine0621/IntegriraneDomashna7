using System.Diagnostics;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using GeminiVisionApp.Models;
using Microsoft.Extensions.Options;

namespace GeminiVisionApp.Services;

/// <summary>
/// Имплементация на услугата за мултимодален анализ на изображения чрез Google Gemini REST API.
/// </summary>
public class GeminiVisionService : IGeminiVisionService
{
    private readonly HttpClient _httpClient;
    private readonly GeminiOptions _options;
    private readonly ILogger<GeminiVisionService> _logger;

    private static readonly HashSet<string> SupportedMimeTypes = new(StringComparer.OrdinalIgnoreCase)
    {
        "image/png",
        "image/jpeg",
        "image/jpg",
        "image/webp",
        "image/gif"
    };

    public GeminiVisionService(
        HttpClient httpClient,
        IOptions<GeminiOptions> options,
        ILogger<GeminiVisionService> logger)
    {
        _httpClient = httpClient ?? throw new ArgumentNullException(nameof(httpClient));
        _options = options?.Value ?? throw new ArgumentNullException(nameof(options));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
    }

    public async Task<ImageAnalysisResult> AnalyzeImageAsync(
        ImageAnalysisRequest request,
        CancellationToken cancellationToken = default)
    {
        if (request == null)
        {
            throw new ArgumentNullException(nameof(request));
        }

        var stopwatch = Stopwatch.StartNew();

        // Основното изображение + допълнителните (напр. второ изображение за сравнение)
        var inputs = new List<(byte[]? Bytes, string? MimeType)> { (request.ImageBytes, request.MimeType) };
        inputs.AddRange((request.AdditionalImages ?? new List<ImageInput>())
            .Select(i => ((byte[]?)i?.ImageBytes, i?.MimeType)));

        var images = new List<(byte[] Bytes, string MimeType)>();
        for (var index = 0; index < inputs.Count; index++)
        {
            var label = inputs.Count > 1 ? $" №{index + 1}" : string.Empty;
            var (bytes, rawMime) = inputs[index];

            // Валидация на изображението
            if (bytes == null || bytes.Length == 0)
            {
                return new ImageAnalysisResult
                {
                    Success = false,
                    ErrorMessage = $"Липсват данни за изображението{label} (празен файл)."
                };
            }

            // Валидация на MIME типа
            var itemMime = string.IsNullOrWhiteSpace(rawMime) ? "image/png" : rawMime.Trim();
            if (!SupportedMimeTypes.Contains(itemMime))
            {
                return new ImageAnalysisResult
                {
                    Success = false,
                    ErrorMessage = $"Неподдържан формат на изображението{label}: {itemMime}. Поддържани са PNG, JPEG, WEBP и GIF."
                };
            }

            if (itemMime.Equals("image/jpg", StringComparison.OrdinalIgnoreCase))
            {
                itemMime = "image/jpeg";
            }

            images.Add((bytes, itemMime.ToLowerInvariant()));
        }

        var mimeType = string.Join(", ", images.Select(i => i.MimeType));
        var totalSizeBytes = images.Sum(i => i.Bytes.Length);

        // Валидация на API ключа
        if (string.IsNullOrWhiteSpace(_options.ApiKey))
        {
            return new ImageAnalysisResult
            {
                Success = false,
                ErrorMessage = "Не е конфигуриран Gemini API ключ."
            };
        }

        var model = string.IsNullOrWhiteSpace(request.ModelName)
            ? _options.DefaultModel
            : request.ModelName.Trim();

        var prompt = string.IsNullOrWhiteSpace(request.Prompt)
            ? "Опиши подробно какво се вижда на това изображение на български език."
            : request.Prompt.Trim();

        // Формиране на JSON payload за generateContent:
        // текстовият промпт, последван от всяко изображение като отделна inline_data част.
        // При повече от едно изображение всяко се предхожда от етикет, за да може
        // моделът да ги различава в отговора („Изображение 1“, „Изображение 2“).
        var parts = new List<object> { new { text = prompt } };
        for (var index = 0; index < images.Count; index++)
        {
            if (images.Count > 1)
            {
                parts.Add(new { text = $"Изображение {index + 1}:" });
            }

            parts.Add(new
            {
                inline_data = new
                {
                    mime_type = images[index].MimeType,
                    data = Convert.ToBase64String(images[index].Bytes)
                }
            });
        }

        var payload = new
        {
            contents = new[]
            {
                new { parts }
            }
        };

        var jsonPayload = JsonSerializer.Serialize(payload, new JsonSerializerOptions
        {
            Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping
        });
        var baseUrl = _options.BaseUrl.TrimEnd('/');
        var endpointUrl = $"{baseUrl}/{model}:generateContent?key={Uri.EscapeDataString(_options.ApiKey)}";

        try
        {
            using var content = new StringContent(jsonPayload, Encoding.UTF8, "application/json");
            using var response = await _httpClient.PostAsync(endpointUrl, content, cancellationToken);
            var responseBody = await response.Content.ReadAsStringAsync(cancellationToken);

            stopwatch.Stop();

            if (!response.IsSuccessStatusCode)
            {
                _logger.LogWarning("Gemini API върна грешка {StatusCode}: {Body}", response.StatusCode, responseBody);
                return new ImageAnalysisResult
                {
                    Success = false,
                    ModelUsed = model,
                    PromptUsed = prompt,
                    MimeType = mimeType,
                    ImageSizeBytes = totalSizeBytes,
                    ImageCount = images.Count,
                    ElapsedMilliseconds = stopwatch.ElapsedMilliseconds,
                    ErrorMessage = $"Грешка от Gemini API ({(int)response.StatusCode}): {ExtractApiError(responseBody)}"
                };
            }

            var extractedText = ExtractTextFromResponse(responseBody);
            if (string.IsNullOrWhiteSpace(extractedText))
            {
                return new ImageAnalysisResult
                {
                    Success = false,
                    ModelUsed = model,
                    PromptUsed = prompt,
                    MimeType = mimeType,
                    ImageSizeBytes = totalSizeBytes,
                    ImageCount = images.Count,
                    ElapsedMilliseconds = stopwatch.ElapsedMilliseconds,
                    ErrorMessage = "Моделът не върна текстово описание в отговора."
                };
            }

            return new ImageAnalysisResult
            {
                Success = true,
                Description = extractedText,
                ModelUsed = model,
                PromptUsed = prompt,
                MimeType = mimeType,
                ImageSizeBytes = totalSizeBytes,
                ImageCount = images.Count,
                ElapsedMilliseconds = stopwatch.ElapsedMilliseconds
            };
        }
        catch (Exception ex)
        {
            stopwatch.Stop();
            _logger.LogError(ex, "Изключение при комуникация с Gemini API.");
            return new ImageAnalysisResult
            {
                Success = false,
                ModelUsed = model,
                PromptUsed = prompt,
                MimeType = mimeType,
                ImageSizeBytes = totalSizeBytes,
                ImageCount = images.Count,
                ElapsedMilliseconds = stopwatch.ElapsedMilliseconds,
                ErrorMessage = $"Грешка при свързване с Gemini API: {ex.Message}"
            };
        }
    }

    public static string ExtractTextFromResponse(string jsonResponse)
    {
        if (string.IsNullOrWhiteSpace(jsonResponse))
            return string.Empty;

        using var doc = JsonDocument.Parse(jsonResponse);
        var root = doc.RootElement;

        if (root.TryGetProperty("candidates", out var candidates) &&
            candidates.ValueKind == JsonValueKind.Array &&
            candidates.GetArrayLength() > 0)
        {
            var firstCandidate = candidates[0];
            if (firstCandidate.TryGetProperty("content", out var content) &&
                content.TryGetProperty("parts", out var parts) &&
                parts.ValueKind == JsonValueKind.Array)
            {
                var sb = new StringBuilder();
                foreach (var part in parts.EnumerateArray())
                {
                    if (part.TryGetProperty("text", out var textProp) &&
                        textProp.ValueKind == JsonValueKind.String)
                    {
                        sb.AppendLine(textProp.GetString());
                    }
                }
                return sb.ToString().Trim();
            }
        }

        return string.Empty;
    }

    private static string ExtractApiError(string jsonResponse)
    {
        if (string.IsNullOrWhiteSpace(jsonResponse))
            return "Празен отговор от сървъра.";

        try
        {
            using var doc = JsonDocument.Parse(jsonResponse);
            if (doc.RootElement.TryGetProperty("error", out var err) &&
                err.TryGetProperty("message", out var msg))
            {
                return msg.GetString() ?? jsonResponse;
            }
        }
        catch
        {
            // Игнориране на грешка при парсване на грешката
        }

        return jsonResponse;
    }
}
