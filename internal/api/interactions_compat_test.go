package api

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/Mag1cFall/AIStudio2API/internal/aistudio"
)

// TestInteractionTranscriptionConfigMode 验证 transcription_config 支持嵌套 mode 对象及对顶层旧字段的兼容
func TestInteractionTranscriptionConfigMode(t *testing.T) {
	tests := []struct {
		name      string
		raw       string
		wantWord  bool
		wantSpk   bool
		wantSmart bool
		wantVocab bool
	}{
		{
			name:     "nested verbatim with speaker and word timestamps",
			raw:      `{"mode":{"type":"verbatim","diarization_mode":"speaker","timestamp_granularities":["word"]}}`,
			wantWord: true,
			wantSpk:  true,
		},
		{
			name:     "nested verbatim word timestamps only",
			raw:      `{"mode":{"type":"verbatim","timestamp_granularities":["word"]}}`,
			wantWord: true,
		},
		{
			name:    "nested verbatim speaker only",
			raw:     `{"mode":{"type":"verbatim","diarization_mode":"speaker"}}`,
			wantSpk: true,
		},
		{
			name: "nested verbatim empty options",
			raw:  `{"mode":{"type":"verbatim"}}`,
		},
		{
			name:    "nested empty timestamps override legacy word timestamps",
			raw:     `{"mode":{"type":"verbatim","timestamp_granularities":[]},"timestamp_granularities":["word"],"diarization_mode":"speaker"}`,
			wantSpk: true,
		},
		{
			name:     "nested omission keeps legacy word timestamps",
			raw:      `{"mode":{"type":"verbatim"},"timestamp_granularities":["word"]}`,
			wantWord: true,
		},
		{
			name:      "verbatim string mode with vocabulary",
			raw:       `{"mode":"verbatim","custom_vocabulary":["Gemini"]}`,
			wantVocab: true,
		},
		{
			name:     "legacy top-level fields",
			raw:      `{"diarization_mode":"speaker","timestamp_granularities":["word"]}`,
			wantWord: true,
			wantSpk:  true,
		},
		{
			name: "nested empty timestamp granularities disables legacy timestamps",
			raw:  `{"timestamp_granularities":["word"],"mode":{"type":"verbatim","timestamp_granularities":[]}}`,
		},
		{
			name:     "nested mode overrides top-level fields",
			raw:      `{"diarization_mode":"none","timestamp_granularities":[],"mode":{"type":"verbatim","diarization_mode":"speaker","timestamp_granularities":["word"]}}`,
			wantWord: true,
			wantSpk:  true,
		},
		{
			name:      "smart string mode",
			raw:       `{"mode":"smart"}`,
			wantSmart: true,
		},
		{
			name:      "smart object mode",
			raw:       `{"mode":{"type":"smart"}}`,
			wantSmart: true,
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			var cfg interactionTranscriptionConfig
			if err := json.Unmarshal([]byte(test.raw), &cfg); err != nil {
				t.Fatalf("unmarshal failed: %v", err)
			}
			got, err := cfg.config()
			if err != nil {
				t.Fatalf("config() error: %v", err)
			}
			if got.WordTimestamps != test.wantWord || got.SpeakerLabels != test.wantSpk || got.SmartTranscription != test.wantSmart {
				t.Fatalf("got WordTimestamps=%v SpeakerLabels=%v SmartTranscription=%v, want (%v, %v, %v)",
					got.WordTimestamps, got.SpeakerLabels, got.SmartTranscription, test.wantWord, test.wantSpk, test.wantSmart)
			}
			if (len(got.CustomVocabulary) > 0) != test.wantVocab {
				t.Fatalf("unexpected custom vocabulary: %v", got.CustomVocabulary)
			}
		})
	}
}

func TestInteractionTranscriptionConfigInvalidArgument(t *testing.T) {
	handler := newInteractionCompatHandler(&mockInteractionService{})
	for name, config := range map[string]string{
		"missing type":              `{"mode":{}}`,
		"unknown object type":       `{"mode":{"type":"other"}}`,
		"unknown string mode":       `{"mode":"other"}`,
		"smart with diarization":    `{"mode":{"type":"smart","diarization_mode":"speaker"}}`,
		"smart with timestamps":     `{"mode":{"type":"smart","timestamp_granularities":["word"]}}`,
		"smart with legacy option":  `{"mode":"smart","timestamp_granularities":["word"]}`,
		"verbatim with source text": `{"mode":{"type":"verbatim","source_text":"edit me"}}`,
		"unsupported voice editing": `{"mode":{"type":"smart","source_text":"edit me"}}`,
	} {
		t.Run(name, func(t *testing.T) {
			body := `{"model":"gemini-3.5-transcribe","input":"hi","stream":true,"generation_config":{"transcription_config":` + config + `}}`
			req := httptest.NewRequest(http.MethodPost, "/v1beta/interactions", strings.NewReader(body))
			req.Header.Set("Content-Type", "application/json")
			rec := httptest.NewRecorder()
			handler.ServeHTTP(rec, req)
			if rec.Code != http.StatusBadRequest || !strings.HasPrefix(rec.Header().Get("Content-Type"), "application/json") ||
				!json.Valid(rec.Body.Bytes()) || !strings.Contains(rec.Body.String(), `"INVALID_ARGUMENT"`) {
				t.Fatalf("status=%d headers=%v body=%s", rec.Code, rec.Header(), rec.Body.String())
			}
		})
	}
}

func newInteractionCompatHandler(service *mockInteractionService) http.Handler {
	return NewHandler(service, Config{APIKeys: func() string { return "" }})
}

type mockInteractionService struct {
	mu       sync.Mutex
	files    map[string]aistudio.FileMetadata
	contents map[string][]byte
	generate func(context.Context, aistudio.GenerateRequest) (<-chan aistudio.Event, error)
}

func (m *mockInteractionService) Models(context.Context) ([]aistudio.Model, error) {
	return []aistudio.Model{{ID: "gemini-3.5-flash-lite"}}, nil
}

func (m *mockInteractionService) CountTokens(context.Context, aistudio.TokenCountRequest) (aistudio.TokenCount, error) {
	return aistudio.TokenCount{}, nil
}

func (m *mockInteractionService) Generate(ctx context.Context, req aistudio.GenerateRequest) (<-chan aistudio.Event, error) {
	return m.generate(ctx, req)
}

func (m *mockInteractionService) UploadFile(_ context.Context, req aistudio.UploadRequest) (aistudio.FileRef, error) {
	data, err := io.ReadAll(req.Reader)
	if err != nil {
		return aistudio.FileRef{}, err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.files == nil {
		m.files = make(map[string]aistudio.FileMetadata)
		m.contents = make(map[string][]byte)
	}
	driveID := fmt.Sprintf("drives_long_upstream_id_%d_1234567890abcdefg", len(m.files)+1)
	m.files[driveID] = aistudio.FileMetadata{
		ID:        driveID,
		Name:      req.Name,
		MIME:      req.MIME,
		Purpose:   req.Purpose,
		Size:      int64(len(data)),
		CreatedAt: time.Now().UTC(),
		Alias:     req.Alias,
	}
	m.contents[driveID] = data
	return aistudio.FileRef{ID: driveID, Name: req.Name, MIME: req.MIME}, nil
}

func (m *mockInteractionService) FileMetadata(_ context.Context, fileID string) (aistudio.FileMetadata, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	meta, ok := m.files[fileID]
	if !ok {
		return aistudio.FileMetadata{}, aistudio.ErrResourceNotFound
	}
	return meta, nil
}

func (m *mockInteractionService) ListFiles(context.Context) ([]aistudio.FileMetadata, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	out := make([]aistudio.FileMetadata, 0, len(m.files))
	for _, meta := range m.files {
		out = append(out, meta)
	}
	return out, nil
}

func (m *mockInteractionService) DownloadFile(_ context.Context, fileID string) (aistudio.MediaStream, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	meta, ok := m.files[fileID]
	if !ok {
		return aistudio.MediaStream{}, aistudio.ErrResourceNotFound
	}
	data := m.contents[fileID]
	return aistudio.MediaStream{
		Body: io.NopCloser(bytes.NewReader(data)),
		MIME: meta.MIME,
		Name: meta.Name,
		Size: meta.Size,
	}, nil
}

func (m *mockInteractionService) DeleteFile(_ context.Context, fileID string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, ok := m.files[fileID]; !ok {
		return aistudio.ErrResourceNotFound
	}
	delete(m.files, fileID)
	delete(m.contents, fileID)
	return nil
}

// TestInteractionStreamDoneSentinel 验证 Interactions 流式响应、错误流、重放与后台流均以具名 done 帧结束
func TestInteractionStreamDoneSentinel(t *testing.T) {
	const done = "event: done\ndata: [DONE]\n\n"
	t.Run("completion and replay", func(t *testing.T) {
		svc := &mockInteractionService{
			generate: func(_ context.Context, _ aistudio.GenerateRequest) (<-chan aistudio.Event, error) {
				ch := make(chan aistudio.Event, 2)
				ch <- aistudio.Event{Kind: aistudio.EventText, Text: "ok"}
				ch <- aistudio.Event{Kind: aistudio.EventFinish, FinishReason: "STOP"}
				close(ch)
				return ch, nil
			},
		}
		handler := newInteractionCompatHandler(svc)

		req := httptest.NewRequest(http.MethodPost, "/v1beta/interactions", strings.NewReader(`{"model":"gemini-3.5-flash-lite","input":"hi","stream":true}`))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, req)

		if rec.Code != http.StatusOK {
			t.Fatalf("status=%d body=%s", rec.Code, rec.Body.String())
		}
		body := rec.Body.String()
		for _, want := range []string{"event: interaction.created", "event: step.start", "event: step.delta", "event: step.stop", "event: interaction.completed"} {
			if !strings.Contains(body, want) {
				t.Fatalf("stream missing %q:\n%s", want, body)
			}
		}
		if !strings.HasSuffix(body, done) {
			t.Fatalf("stream missing final frame %q:\n%s", done, body)
		}

		// 从 interaction.created 抽取交互 ID 验证 replayInteraction（含完整重放与断点续接）
		var id string
		for _, line := range strings.Split(body, "\n") {
			if data, ok := strings.CutPrefix(line, "data: "); ok && strings.Contains(data, `"interaction.created"`) {
				var evt struct {
					Interaction struct {
						ID string `json:"id"`
					} `json:"interaction"`
				}
				if err := json.Unmarshal([]byte(data), &evt); err == nil && evt.Interaction.ID != "" {
					id = evt.Interaction.ID
					break
				}
			}
		}
		if id == "" {
			t.Fatalf("failed to extract interaction id from:\n%s", body)
		}

		for _, query := range []string{"?stream=true", "?stream=true&last_event_id=1"} {
			replayReq := httptest.NewRequest(http.MethodGet, "/v1beta/interactions/"+id+query, nil)
			replayRec := httptest.NewRecorder()
			handler.ServeHTTP(replayRec, replayReq)
			if replayRec.Code != http.StatusOK {
				t.Fatalf("replay %s status=%d body=%s", query, replayRec.Code, replayRec.Body.String())
			}
			if !strings.HasSuffix(replayRec.Body.String(), done) {
				t.Fatalf("replay %s missing final frame %q:\n%s", query, done, replayRec.Body.String())
			}
		}
	})

	t.Run("mid-stream error", func(t *testing.T) {
		svc := &mockInteractionService{
			generate: func(_ context.Context, _ aistudio.GenerateRequest) (<-chan aistudio.Event, error) {
				ch := make(chan aistudio.Event, 2)
				ch <- aistudio.Event{Kind: aistudio.EventText, Text: "partial"}
				ch <- aistudio.Event{Kind: aistudio.EventError, Err: errors.New("upstream boom")}
				close(ch)
				return ch, nil
			},
		}
		handler := newInteractionCompatHandler(svc)

		req := httptest.NewRequest(http.MethodPost, "/v1beta/interactions", strings.NewReader(`{"model":"gemini-3.5-flash-lite","input":"hi","stream":true}`))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, req)

		body := rec.Body.String()
		if !strings.Contains(body, "event: error\n") || !strings.HasSuffix(body, done) {
			t.Fatalf("error stream missing error event or [DONE]:\n%s", body)
		}
	})

	t.Run("background stream", func(t *testing.T) {
		svc := &mockInteractionService{
			generate: func(_ context.Context, _ aistudio.GenerateRequest) (<-chan aistudio.Event, error) {
				ch := make(chan aistudio.Event, 2)
				ch <- aistudio.Event{Kind: aistudio.EventText, Text: "bg ok"}
				ch <- aistudio.Event{Kind: aistudio.EventFinish, FinishReason: "STOP"}
				close(ch)
				return ch, nil
			},
		}
		handler := newInteractionCompatHandler(svc)

		req := httptest.NewRequest(http.MethodPost, "/v1beta/interactions", strings.NewReader(`{"model":"gemini-3.5-flash-lite","input":"hi","stream":true,"background":true}`))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, req)

		if rec.Code != http.StatusOK || !strings.HasSuffix(rec.Body.String(), done) {
			t.Fatalf("background stream status=%d body:\n%s", rec.Code, rec.Body.String())
		}
	})

	t.Run("background pre-stream error", func(t *testing.T) {
		svc := &mockInteractionService{
			generate: func(_ context.Context, _ aistudio.GenerateRequest) (<-chan aistudio.Event, error) {
				return nil, errors.New("pre-stream failure")
			},
		}
		handler := newInteractionCompatHandler(svc)
		for _, background := range []bool{false, true} {
			payload := fmt.Sprintf(`{"model":"gemini-3.5-flash-lite","input":"hi","stream":true,"background":%t}`, background)
			req := httptest.NewRequest(http.MethodPost, "/v1beta/interactions", strings.NewReader(payload))
			req.Header.Set("Content-Type", "application/json")
			rec := httptest.NewRecorder()
			handler.ServeHTTP(rec, req)
			if rec.Code < 400 || !strings.HasPrefix(rec.Header().Get("Content-Type"), "application/json") || !json.Valid(rec.Body.Bytes()) {
				t.Fatalf("background=%t: expected HTTP JSON error, got status=%d headers=%v body=%s", background, rec.Code, rec.Header(), rec.Body.String())
			}
		}
		req := httptest.NewRequest(http.MethodPost, "/v1beta/interactions", strings.NewReader(`{"model":"gemini-3.5-flash-lite","input":"hi","background":true}`))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("status=%d body=%s", rec.Code, rec.Body.String())
		}
		var started struct {
			ID string `json:"id"`
		}
		if err := json.Unmarshal(rec.Body.Bytes(), &started); err != nil || started.ID == "" {
			t.Fatalf("failed to decode started interaction: err=%v body=%s", err, rec.Body.String())
		}

		statusReq := httptest.NewRequest(http.MethodGet, "/v1beta/interactions/"+started.ID, nil)
		statusRec := httptest.NewRecorder()
		handler.ServeHTTP(statusRec, statusReq)
		var status struct {
			Status string              `json:"status"`
			Errors []map[string]string `json:"errors"`
		}
		if err := json.Unmarshal(statusRec.Body.Bytes(), &status); err != nil ||
			statusRec.Code != http.StatusOK || status.Status != "failed" || len(status.Errors) != 1 ||
			status.Errors[0]["code"] != "INTERNAL" || status.Errors[0]["message"] != "pre-stream failure" {
			t.Fatalf("failed interaction status=%d err=%v body=%s", statusRec.Code, err, statusRec.Body.String())
		}

		followReq := httptest.NewRequest(http.MethodGet, "/v1beta/interactions/"+started.ID+"?stream=true", nil)
		followRec := httptest.NewRecorder()
		handler.ServeHTTP(followRec, followReq)
		if followRec.Code != http.StatusOK {
			t.Fatalf("follow status=%d body=%s", followRec.Code, followRec.Body.String())
		}
		body := followRec.Body.String()
		if !strings.Contains(body, "event: error\n") || !strings.HasSuffix(body, done) {
			t.Fatalf("background pre-stream error log missing error or [DONE]:\n%s", body)
		}
	})
}

// TestInteractionCancelledReplay 验证取消后重放后台事件时输出终态与 [DONE]。
func TestInteractionCancelledReplay(t *testing.T) {
	service := &mockInteractionService{
		generate: func(ctx context.Context, _ aistudio.GenerateRequest) (<-chan aistudio.Event, error) {
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			case <-time.After(5 * time.Second):
				return nil, errors.New("timed out waiting for cancellation")
			}
		},
	}
	handler := httptest.NewServer(newInteractionCompatHandler(service))
	defer handler.Close()
	client := handler.Client()
	client.Timeout = 5 * time.Second
	endpoint := handler.URL + "/v1beta/interactions"
	started, err := client.Post(endpoint, "application/json", strings.NewReader(`{"model":"gemini-3.5-flash-lite","input":"hi","background":true}`))
	if err != nil {
		t.Fatal(err)
	}
	var interaction struct {
		ID string `json:"id"`
	}
	err = json.NewDecoder(started.Body).Decode(&interaction)
	started.Body.Close()
	if err != nil || started.StatusCode != http.StatusOK || interaction.ID == "" {
		t.Fatalf("start status=%d id=%q err=%v", started.StatusCode, interaction.ID, err)
	}
	endpoint += "/" + interaction.ID
	cancelled, err := client.Post(endpoint+"/cancel", "application/json", nil)
	if err != nil {
		t.Fatal(err)
	}
	cancelled.Body.Close()
	if cancelled.StatusCode != http.StatusOK {
		t.Fatalf("cancel status=%d", cancelled.StatusCode)
	}
	replay, err := client.Get(endpoint + "?stream=true")
	if err != nil {
		t.Fatal(err)
	}
	defer replay.Body.Close()
	body, err := io.ReadAll(replay.Body)
	if err != nil || replay.StatusCode != http.StatusOK ||
		!bytes.Contains(body, []byte("event: interaction.completed\n")) ||
		!bytes.Contains(body, []byte(`"status":"cancelled"`)) ||
		!bytes.HasSuffix(body, []byte("data: [DONE]\n\n")) {
		t.Fatalf("replay status=%d err=%v body=%s", replay.StatusCode, err, body)
	}
}

// TestGeminiFileUploadAutoShortAlias 验证自动生成短文件 ID（≤40 字符）、解析与旧版编码 ID 兼容
func TestGeminiFileUploadAutoShortAlias(t *testing.T) {
	svc := &mockInteractionService{}

	meta, err := uploadGeminiFile(context.Background(), svc, "", "clip.wav", "audio/wav", bytes.NewReader([]byte("RIFFdata")))
	if err != nil {
		t.Fatalf("uploadGeminiFile failed: %v", err)
	}
	if len(meta.Alias) != 26 || strings.Trim(meta.Alias, "abcdefghijklmnopqrstuvwxyz0123456789") != "" {
		t.Fatalf("generated alias %q (len=%d) invalid", meta.Alias, len(meta.Alias))
	}

	resource := geminiFileObject(meta)
	if resource.Name != "files/"+meta.Alias || resource.URI != geminiFilesURIPrefix+meta.Alias {
		t.Fatalf("unexpected resource: %#v", resource)
	}

	for _, ref := range []string{meta.Alias, "files/" + meta.Alias} {
		driveID, found, err := geminiFileDriveID(context.Background(), svc, ref)
		if err != nil || !found || driveID != meta.ID {
			t.Fatalf("geminiFileDriveID(%q) = (%q, %v, %v), want %q", ref, driveID, found, err, meta.ID)
		}
	}

	contents := []aistudio.Content{{
		Role:  aistudio.RoleUser,
		Parts: []aistudio.Part{{File: &aistudio.FileRef{ID: resource.URI + "?alt=media"}}},
	}}
	if err := resolveGeminiFileNames(context.Background(), svc, contents); err != nil {
		t.Fatalf("resolveGeminiFileNames failed: %v", err)
	}
	if got := contents[0].Parts[0].File.ID; got != meta.ID {
		t.Fatalf("resolved file ID = %q, want %q", got, meta.ID)
	}

	// 显式指定别名保持原样
	custom, err := uploadGeminiFile(context.Background(), svc, "my-custom-id-123", "clip.wav", "audio/wav", bytes.NewReader([]byte("RIFFdata")))
	if err != nil {
		t.Fatalf("custom alias upload failed: %v", err)
	}
	if custom.Alias != "my-custom-id-123" {
		t.Fatalf("custom alias = %q, want my-custom-id-123", custom.Alias)
	}

	// 旧版超过 40 字符的 Base32 编码 ID 仍可解码
	legacyDriveID := "drives_long_upstream_id_1234567890abcdefg"
	legacyID := geminiFileID(legacyDriveID)
	if len(legacyID) <= 40 {
		t.Fatalf("expected legacy ID > 40 chars, got %d", len(legacyID))
	}
	decoded, ok := geminiDriveID(legacyID)
	if !ok || decoded != legacyDriveID {
		t.Fatalf("geminiDriveID(%q) = (%q, %v), want %q", legacyID, decoded, ok, legacyDriveID)
	}
	decodedURI, ok := geminiUploadedFileID(geminiFilesURIPrefix + legacyID)
	if !ok || decodedURI != legacyDriveID {
		t.Fatalf("geminiUploadedFileID = (%q, %v), want %q", decodedURI, ok, legacyDriveID)
	}
}

// TestInteractionWordInfosSpeakerOnly 验证无逐词时间但带说话人标签时保留整段说话人注释且不附带起止时间
func TestInteractionWordInfosSpeakerOnly(t *testing.T) {
	svc := &mockInteractionService{
		generate: func(context.Context, aistudio.GenerateRequest) (<-chan aistudio.Event, error) {
			ch := make(chan aistudio.Event, 3)
			ch <- aistudio.Event{Kind: aistudio.EventText, Part: aistudio.Part{
				Text: "¡Hola!", Transcript: &aistudio.TranscriptMetadata{Text: "¡Hola!", Speaker: "spk:0"},
			}}
			ch <- aistudio.Event{Kind: aistudio.EventText, Part: aistudio.Part{
				Text: "你好。", Transcript: &aistudio.TranscriptMetadata{Text: "你好。", Speaker: "spk:1"},
			}}
			ch <- aistudio.Event{Kind: aistudio.EventFinish, FinishReason: "STOP"}
			close(ch)
			return ch, nil
		},
	}
	req := httptest.NewRequest(http.MethodPost, "/v1beta/interactions", strings.NewReader(`{"model":"gemini-3.5-transcribe","input":"hi"}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	newInteractionCompatHandler(svc).ServeHTTP(rec, req)
	var response struct {
		Steps []struct {
			Content []struct {
				Text        string                       `json:"text"`
				Annotations []map[string]json.RawMessage `json:"annotations"`
			} `json:"content"`
		} `json:"steps"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &response); rec.Code != http.StatusOK || err != nil {
		t.Fatalf("status=%d err=%v body=%s", rec.Code, err, rec.Body.String())
	}
	if len(response.Steps) != 1 || len(response.Steps[0].Content) != 1 || response.Steps[0].Content[0].Text != "¡Hola!你好。" {
		t.Fatalf("expected one merged text item, got %s", rec.Body.String())
	}
	annotations := response.Steps[0].Content[0].Annotations
	want := []map[string]any{
		{"type": "word_info", "text": "¡Hola!", "speaker": "spk:0", "start_index": 0, "end_index": 7},
		{"type": "word_info", "text": "你好。", "speaker": "spk:1", "start_index": 7, "end_index": 16},
	}
	if len(annotations) != len(want) {
		t.Fatalf("expected two annotations, got %s", rec.Body.String())
	}
	for i, fields := range want {
		got, _ := json.Marshal(annotations[i])
		expected, _ := json.Marshal(fields)
		if !bytes.Equal(got, expected) {
			t.Fatalf("annotation[%d] = %s, want %s", i, got, expected)
		}
	}
}

// TestInteractionTranscriptSegmentsSpaced 验证相邻转录片段之间补空格，中日文片段之间不补，说话人注释不含补入的空格
func TestInteractionTranscriptSegmentsSpaced(t *testing.T) {
	segments := []struct{ text, speaker string }{{"I packed pears.", "spk:0"}, {"I brought six.", "spk:1"}, {"你好。", "spk:0"}, {"再见。", "spk:1"}}
	svc := &mockInteractionService{
		generate: func(context.Context, aistudio.GenerateRequest) (<-chan aistudio.Event, error) {
			ch := make(chan aistudio.Event, len(segments)+1)
			for _, segment := range segments {
				ch <- aistudio.Event{Kind: aistudio.EventText, Part: aistudio.Part{
					Text: segment.text, Transcript: &aistudio.TranscriptMetadata{Text: segment.text, Speaker: segment.speaker},
				}}
			}
			ch <- aistudio.Event{Kind: aistudio.EventFinish, FinishReason: "STOP"}
			close(ch)
			return ch, nil
		},
	}
	req := httptest.NewRequest(http.MethodPost, "/v1beta/interactions", strings.NewReader(`{"model":"gemini-3.5-transcribe","input":"hi"}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	newInteractionCompatHandler(svc).ServeHTTP(rec, req)
	var response struct {
		Steps []struct {
			Content []struct {
				Text        string `json:"text"`
				Annotations []struct {
					Text  string `json:"text"`
					Start int    `json:"start_index"`
					End   int    `json:"end_index"`
				} `json:"annotations"`
			} `json:"content"`
		} `json:"steps"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &response); rec.Code != http.StatusOK || err != nil || len(response.Steps) != 1 || len(response.Steps[0].Content) != 1 {
		t.Fatalf("status=%d err=%v body=%s", rec.Code, err, rec.Body.String())
	}
	content := response.Steps[0].Content[0]
	if content.Text != "I packed pears. I brought six.你好。再见。" {
		t.Fatalf("text=%q", content.Text)
	}
	for _, annotation := range content.Annotations {
		if content.Text[annotation.Start:annotation.End] != annotation.Text || strings.TrimSpace(annotation.Text) != annotation.Text {
			t.Fatalf("annotation %+v does not match text %q", annotation, content.Text)
		}
	}
}

// TestVoiceKeyRoundTrip 验证复刻密钥可还原预置音色与描述，其他 voicekey_ 原样交给上游
func TestVoiceKeyRoundTrip(t *testing.T) {
	key := encodeVoiceKey(voiceKey{Voice: "Kore", Input: "A warm narrator."})
	decoded, ok := decodeVoiceKey(key)
	if !ok || decoded.Voice != "Kore" || decoded.Input != "A warm narrator." {
		t.Fatalf("decodeVoiceKey(%q) = %+v, %v", key, decoded, ok)
	}
	if _, ok := decodeVoiceKey("voicekey_upstream-issued-key"); ok {
		t.Fatal("foreign voice key decoded as a local key")
	}
}
