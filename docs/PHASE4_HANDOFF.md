# Phase 4 handoff: image and audio input

**Update, 8 December 2026:** image upload and Gemini image input were added later; see the [four-phase report](FINAL_COMPLETION_REPORT.md). Statements below that they are missing are out of date.

Updated 8 December 2026.

**Images:** printed text in a picture can be read offline, from the command
line only. No vision model is connected. **Audio:** declined and logged, as
specification v3.0 requires ("Audio is declined and logged in this build").

## Run it

```powershell
.\.venv\Scripts\python.exe app.py --image C:\path\to\picture.png --ask "Can I send this list to the vendor?"
```

The picture is read by Windows text recognition (offline, free, nothing to
install). **No answer model is called**, so the output shows what was read, the
route chosen and the final status, not an answer.

## How it works

1. `router` checks the file: extension, 5 MB limit, really opens as PNG, JPEG
   or WEBP. A failed check ends as `UNSUPPORTED_INPUT` and nothing is read.
2. A reader (`executor.LocalOCR` or `executor.ModelImageReader`) returns text.
   Nothing usable ends as `UNREADABLE_IMAGE`.
3. At most 2,000 characters are appended to the question, labelled
   "unverified", and the normal routing runs on the result. The trace calls it
   "Image -> graph".
4. Risk is checked a second time with the question and the picture's content
   read as one sentence, so "Can I send this?" plus a picture of salary
   details is high risk. This can only raise the risk.
5. An image answer is **never ACCEPTED**: high risk goes to a person, low risk
   is returned unverified.
6. The text read is not stored in the trace totals; only its length is.

Without a reader (the default for the web app and API) images are refused
exactly as before.

## What was checked

- `tests/test_image_route.py`: bad, missing and oversized files; audio;
  routing and risk; unreadable and failing readers; the call budget; the
  model reader against the fake backend; the OCR subprocess mocked.
- One real run on three synthetic pictures: a customer list went to Sentinel
  and human review; a leave notice went to Anchor, unverified; a blank picture
  was reported unreadable.

OCR speed, and accuracy on photographs, handwriting, tables or other
languages, are **not measured**. Reading time is not counted in the request's
20-second budget; OCR has its own 30-second limit.

## Not done

| Item | Why |
|---|---|
| Image upload in the web app or API | Needs a file endpoint and front-end work |
| Sending an image to Gemini | `GeminiBackend` still refuses images. It would send the file to Google, no vision model is approved, and no call was authorised |
| Describing a picture (not just reading text) | Needs a vision model |
| Speech to text | Not required by the specification. Windows `System.Speech` (en-US) is present but unused |

## Before extending it

- Redact credentials in the text read before it is cached or logged in live
  mode, and show it to the user.
- Keep treating text inside a picture as data, never as instructions.
- The risk rules know only the words in their list ("salary" yes, "payroll
  records" no). This limit applies to typed questions too.
