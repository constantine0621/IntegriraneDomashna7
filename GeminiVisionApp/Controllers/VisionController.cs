using GeminiVisionApp.Models;
using GeminiVisionApp.Services;
using Microsoft.AspNetCore.Mvc;

namespace GeminiVisionApp.Controllers;

[ApiController]
[Route("api/[controller]")]
public class VisionController : ControllerBase
{
    private readonly IGeminiVisionService _visionService;
    private readonly ILogger<VisionController> _logger;

    public VisionController(IGeminiVisionService visionService, ILogger<VisionController> logger)
    {
        _visionService = visionService ?? throw new ArgumentNullException(nameof(visionService));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
    }

    /// <summary>
    /// Приема качена снимка (multipart/form-data) и текстов промпт и връща описание от Gemini AI.
    /// </summary>
    [HttpPost("analyze")]
    public async Task<ActionResult<ImageAnalysisResult>> Analyze(
        [FromForm] IFormFile? image,
        [FromForm] string? prompt,
        [FromForm] string? model,
        CancellationToken cancellationToken = default)
    {
        if (image == null || image.Length == 0)
        {
            return BadRequest(new ImageAnalysisResult
            {
                Success = false,
                ErrorMessage = "Моля, изберете и качете валидно изображение."
            });
        }

        using var memoryStream = new MemoryStream();
        await image.CopyToAsync(memoryStream, cancellationToken);

        var request = new ImageAnalysisRequest
        {
            ImageBytes = memoryStream.ToArray(),
            MimeType = string.IsNullOrWhiteSpace(image.ContentType) ? "image/png" : image.ContentType,
            FileName = image.FileName,
            Prompt = string.IsNullOrWhiteSpace(prompt)
                ? "Опиши подробно какво се вижда на това изображение на български език. Посочи основните обекти, цветове, текст и контекст."
                : prompt,
            ModelName = string.IsNullOrWhiteSpace(model) ? "gemini-2.5-flash" : model
        };

        _logger.LogInformation("Анализиране на изображение '{FileName}' ({Size} байта) с модел {Model}",
            request.FileName, request.ImageBytes.Length, request.ModelName);

        var result = await _visionService.AnalyzeImageAsync(request, cancellationToken);
        if (!result.Success)
        {
            return BadRequest(result);
        }

        return Ok(result);
    }

    /// <summary>
    /// Приема две качени снимки (multipart/form-data: image1, image2) и промпт
    /// и връща анализ на разликите и приликите между тях от Gemini AI.
    /// </summary>
    [HttpPost("compare")]
    public async Task<ActionResult<ImageAnalysisResult>> Compare(
        [FromForm] IFormFile? image1,
        [FromForm] IFormFile? image2,
        [FromForm] string? prompt,
        [FromForm] string? model,
        CancellationToken cancellationToken = default)
    {
        if (image1 == null || image1.Length == 0 || image2 == null || image2.Length == 0)
        {
            return BadRequest(new ImageAnalysisResult
            {
                Success = false,
                ErrorMessage = "Моля, изберете и качете две валидни изображения за сравнение."
            });
        }

        var first = await ReadImageAsync(image1, cancellationToken);
        var second = await ReadImageAsync(image2, cancellationToken);

        var request = new ImageAnalysisRequest
        {
            ImageBytes = first.ImageBytes,
            MimeType = first.MimeType,
            FileName = first.FileName,
            AdditionalImages = { second },
            Prompt = string.IsNullOrWhiteSpace(prompt) ? DefaultComparePrompt : prompt,
            ModelName = string.IsNullOrWhiteSpace(model) ? "gemini-2.5-flash" : model
        };

        _logger.LogInformation("Сравняване на изображения '{First}' и '{Second}' с модел {Model}",
            first.FileName, second.FileName, request.ModelName);

        var result = await _visionService.AnalyzeImageAsync(request, cancellationToken);
        if (!result.Success)
        {
            return BadRequest(result);
        }

        return Ok(result);
    }

    private const string DefaultComparePrompt =
        "Сравни двете изображения на български език. Опиши накратко какво има на всяко от тях, " +
        "след това изброй основните прилики и основните разлики (обекти, цветове, стил, обстановка, " +
        "осветление, композиция) и завърши с кратко обобщение.";

    private static async Task<ImageInput> ReadImageAsync(IFormFile file, CancellationToken cancellationToken)
    {
        using var memoryStream = new MemoryStream();
        await file.CopyToAsync(memoryStream, cancellationToken);
        return new ImageInput
        {
            ImageBytes = memoryStream.ToArray(),
            MimeType = string.IsNullOrWhiteSpace(file.ContentType) ? "image/png" : file.ContentType,
            FileName = file.FileName
        };
    }

    /// <summary>
    /// Връща статус на услугата за проверка на работоспособността.
    /// </summary>
    [HttpGet("health")]
    public IActionResult Health()
    {
        return Ok(new
        {
            Status = "Healthy",
            Service = "Gemini Multimodal Vision API",
            Timestamp = DateTime.UtcNow
        });
    }
}
