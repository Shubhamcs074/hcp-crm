import React, { useState, useRef, useEffect } from 'react';
import { useSelector, useDispatch } from 'react-redux';
import styled, { createGlobalStyle } from 'styled-components';
import {
  sendChatMessage,
  logInteractionToBackend,
  resetForm,
  dismissSavedBanner,
} from './store/crmSlice';

const GlobalStyle = createGlobalStyle`
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

  * { box-sizing: border-box; }

  body {
    margin: 0;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    background: #0d1117;
    color: #1a2233;
  }
`;

const Shell = styled.div`
  display: grid;
  grid-template-columns: 1.15fr 0.85fr;
  gap: 1px;
  height: 100vh;
  background: #d9dee6;
`;

const FormPanel = styled.div`
  background: #ffffff;
  padding: 28px 32px;
  overflow-y: auto;
`;

const ChatPanel = styled.div`
  background: #f7f8fb;
  display: flex;
  flex-direction: column;
  height: 100vh;
`;

const PanelTitle = styled.h1`
  font-size: 22px;
  font-weight: 700;
  margin: 0 0 4px 0;
  color: #14203a;
`;

const PanelSubtitle = styled.p`
  font-size: 13px;
  color: #6b7690;
  margin: 0 0 20px 0;
  display: flex;
  align-items: center;
  gap: 6px;
`;

const LockIcon = () => (
  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
    <rect x="4" y="11" width="16" height="9" rx="2" />
    <path d="M8 11V7a4 4 0 018 0v4" />
  </svg>
);

const SectionLabel = styled.h2`
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: #8891a5;
  margin: 24px 0 12px 0;
`;

const FieldGrid = styled.div`
  display: grid;
  grid-template-columns: ${(p) => p.cols || '1fr 1fr'};
  gap: 16px;
  margin-bottom: 16px;
`;

const Field = styled.div`
  display: flex;
  flex-direction: column;
  gap: 6px;
`;

const FieldLabel = styled.label`
  font-size: 13px;
  font-weight: 600;
  color: #35405a;
`;

const inputBase = `
  border: 1px solid #dde1ea;
  border-radius: 8px;
  padding: 10px 12px;
  font-size: 14px;
  font-family: 'Inter', sans-serif;
  background: #eef0f5;
  color: #7c8398;
  cursor: not-allowed;
`;

const ReadOnlyInput = styled.input`
  ${inputBase}
`;

const ReadOnlyTextarea = styled.textarea`
  ${inputBase}
  resize: none;
  min-height: 70px;
`;

const ChipRow = styled.div`
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  min-height: 34px;
`;

const Chip = styled.span`
  background: ${(p) => p.tone === 'warn' ? '#fdf1e7' : p.tone === 'bad' ? '#fdecec' : '#e9f4ec'};
  color: ${(p) => p.tone === 'warn' ? '#9a5b1e' : p.tone === 'bad' ? '#a3312c' : '#276b42'};
  border: 1px solid ${(p) => p.tone === 'warn' ? '#f3d8bb' : p.tone === 'bad' ? '#f5cccc' : '#cfe8d7'};
  border-radius: 999px;
  padding: 5px 12px;
  font-size: 12.5px;
  font-weight: 600;
`;

const SentimentBadge = styled.span`
  display: inline-block;
  padding: 8px 12px;
  border-radius: 8px;
  font-size: 14px;
  font-weight: 600;
  background: ${(p) => p.value === 'positive' ? '#e9f4ec' : p.value === 'negative' ? '#fdecec' : '#eef0f5'};
  color: ${(p) => p.value === 'positive' ? '#276b42' : p.value === 'negative' ? '#a3312c' : '#7c8398'};
  border: 1px solid ${(p) => p.value === 'positive' ? '#cfe8d7' : p.value === 'negative' ? '#f5cccc' : '#dde1ea'};
`;

const SentimentRow = styled.div`
  display: flex;
  gap: 22px;
  align-items: center;
  margin-top: 4px;
`;

const SentimentOption = styled.label`
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 14px;
  color: ${(p) => (p.active ? '#14203a' : '#8891a5')};
  font-weight: ${(p) => (p.active ? 600 : 400)};
`;

const RadioDot = styled.span`
  width: 16px;
  height: 16px;
  border-radius: 50%;
  border: 2px solid ${(p) => (p.active ? '#7c3aed' : '#c4c9d6')};
  display: inline-flex;
  align-items: center;
  justify-content: center;

  &::after {
    content: '';
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: ${(p) => (p.active ? '#7c3aed' : 'transparent')};
  }
`;

const SubLabel = styled.h3`
  font-size: 13px;
  font-weight: 700;
  color: #35405a;
  margin: 14px 0 8px 0;
`;

const MaterialsRow = styled.div`
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 12px;
  padding-bottom: 10px;
  margin-bottom: 10px;
  border-bottom: 1px solid #eef0f5;
`;

const GhostButton = styled.button`
  background: #ffffff;
  border: 1px solid #dde1ea;
  border-radius: 7px;
  padding: 7px 12px;
  font-size: 13px;
  font-weight: 600;
  color: #35405a;
  cursor: not-allowed;
  white-space: nowrap;
`;

const EmptyNote = styled.span`
  font-size: 13px;
  color: #9aa2b5;
  font-style: italic;
`;

const SaveBar = styled.div`
  margin-top: 28px;
  display: flex;
  align-items: center;
  gap: 12px;
`;

const SaveButton = styled.button`
  background: #2f6fed;
  color: white;
  border: none;
  border-radius: 8px;
  padding: 11px 22px;
  font-size: 14px;
  font-weight: 600;
  cursor: pointer;
  opacity: ${(p) => (p.disabled ? 0.5 : 1)};

  &:hover { background: ${(p) => (p.disabled ? '#2f6fed' : '#2559c9')}; }
`;

const ResetButton = styled.button`
  background: transparent;
  color: #6b7690;
  border: 1px solid #dde1ea;
  border-radius: 8px;
  padding: 11px 18px;
  font-size: 14px;
  font-weight: 600;
  cursor: pointer;

  &:hover { border-color: #b7bfd1; }
`;

const Banner = styled.div`
  margin-top: 14px;
  padding: 10px 14px;
  border-radius: 8px;
  font-size: 13px;
  font-weight: 500;
  background: ${(p) => (p.tone === 'error' ? '#fdecec' : '#e9f4ec')};
  color: ${(p) => (p.tone === 'error' ? '#a3312c' : '#276b42')};
`;

const ChatHeader = styled.div`
  padding: 22px 24px 16px 24px;
  border-bottom: 1px solid #e6e9f0;
`;

const ChatTitle = styled.div`
  display: flex;
  align-items: center;
  gap: 8px;
  font-weight: 700;
  font-size: 16px;
  color: #2f6fed;
`;

const ChatSubtitle = styled.div`
  font-size: 12.5px;
  color: #8891a5;
  margin-top: 4px;
`;

const ChatStream = styled.div`
  flex: 1;
  overflow-y: auto;
  padding: 20px 24px;
  display: flex;
  flex-direction: column;
  gap: 12px;
`;

const Bubble = styled.div`
  max-width: 90%;
  padding: 12px 16px;
  border-radius: 14px;
  font-size: 14px;
  line-height: 1.5;
  align-self: ${(p) => (p.role === 'user' ? 'flex-end' : 'flex-start')};
  background: ${(p) => (p.role === 'user' ? '#2f6fed' : '#e7f0ff')};
  color: ${(p) => (p.role === 'user' ? '#ffffff' : '#1a2233')};
  border-bottom-right-radius: ${(p) => (p.role === 'user' ? '2px' : '14px')};
  border-bottom-left-radius: ${(p) => (p.role === 'user' ? '14px' : '2px')};
`;

const TypingBubble = styled(Bubble)`
  font-style: italic;
  color: #6b7690;
  background: #eef0f5;
`;

const ChatInputRow = styled.form`
  display: flex;
  gap: 10px;
  padding: 16px 20px;
  border-top: 1px solid #e6e9f0;
  background: #ffffff;
`;

const ChatTextarea = styled.textarea`
  flex: 1;
  border: 1px solid #dde1ea;
  border-radius: 10px;
  padding: 11px 14px;
  font-size: 14px;
  font-family: 'Inter', sans-serif;
  resize: none;
  min-height: 44px;
  max-height: 120px;

  &:focus { outline: none; border-color: #2f6fed; }
`;

const SendButton = styled.button`
  background: #2f6fed;
  color: white;
  border: none;
  border-radius: 10px;
  padding: 0 20px;
  font-size: 14px;
  font-weight: 700;
  cursor: pointer;
  opacity: ${(p) => (p.disabled ? 0.5 : 1)};
`;

const INTERACTION_TYPES = ['Meeting', 'Call', 'Conference', 'Email', 'Virtual Meeting'];

function FieldChips({ items, emptyText }) {
  if (!items || items.length === 0) {
    return <ChipRow><EmptyNote>{emptyText}</EmptyNote></ChipRow>;
  }
  return (
    <ChipRow>
      {items.map((item, i) => (
        <Chip key={i}>{item}</Chip>
      ))}
    </ChipRow>
  );
}

export default function App() {
  const dispatch = useDispatch();
  const {
    formState,
    chatHistory,
    isSending,
    isSaving,
    complianceResults,
    savedBanner,
    error,
  } = useSelector((state) => state.crm);

  const [draft, setDraft] = useState('');
  const streamEndRef = useRef(null);

  useEffect(() => {
    streamEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [chatHistory, isSending]);

  const handleSend = (e) => {
    e.preventDefault();
    const trimmed = draft.trim();
    if (!trimmed || isSending) return;
    dispatch(sendChatMessage(trimmed));
    setDraft('');
  };

  const handleLog = () => {
    dispatch(logInteractionToBackend());
  };

  const canSave = Boolean(formState.hcp_name);

  return (
    <>
      <GlobalStyle />
      <Shell>
        <FormPanel>
          <PanelTitle>Log HCP Interaction</PanelTitle>
          <PanelSubtitle>
            <LockIcon /> Fields are populated by the AI Assistant — describe the interaction on the right
          </PanelSubtitle>

          <SectionLabel>Interaction Details</SectionLabel>
          <FieldGrid>
            <Field>
              <FieldLabel>HCP Name</FieldLabel>
              <ReadOnlyInput readOnly value={formState.hcp_name || ''} placeholder="Search or select HCP..." />
            </Field>
            <Field>
              <FieldLabel>Interaction Type</FieldLabel>
              <ReadOnlyInput
                readOnly
                value={INTERACTION_TYPES.includes(formState.interaction_type) ? formState.interaction_type : 'Meeting'}
              />
            </Field>
          </FieldGrid>

          <FieldGrid>
            <Field>
              <FieldLabel>Date</FieldLabel>
              <ReadOnlyInput readOnly value={formState.interaction_date || ''} placeholder="mm/dd/yyyy" />
            </Field>
            <Field>
              <FieldLabel>Time</FieldLabel>
              <ReadOnlyInput readOnly value={formState.interaction_time || ''} placeholder="--:--" />
            </Field>
          </FieldGrid>

          <Field style={{ marginBottom: 16 }}>
            <FieldLabel>Attendees</FieldLabel>
            <FieldChips items={formState.attendees} emptyText="No attendees added yet." />
          </Field>

          <Field style={{ marginBottom: 16 }}>
            <FieldLabel>Topics Discussed</FieldLabel>
            <ReadOnlyTextarea readOnly value={formState.topics_discussed || ''} placeholder="Enter key discussion points..." />
          </Field>

          <SectionLabel>Materials Shared / Samples Distributed</SectionLabel>

          <SubLabel>Materials Shared</SubLabel>
          <MaterialsRow>
            <FieldChips items={formState.materials_shared} emptyText="No materials added." />
            <GhostButton type="button">🔍 Search/Add</GhostButton>
          </MaterialsRow>

          <SubLabel>Samples Distributed</SubLabel>
          <MaterialsRow>
            <FieldChips items={formState.samples_distributed} emptyText="No samples added." />
            <GhostButton type="button">+ Add Sample</GhostButton>
          </MaterialsRow>

          {complianceResults && complianceResults.length > 0 && (
            <div style={{ marginTop: -2, marginBottom: 16 }}>
              <ChipRow>
                {complianceResults.map((r, i) => (
                  <Chip key={i} tone={r.status === 'approved' ? 'good' : r.status === 'restricted' ? 'bad' : 'warn'}>
                    {r.material}: {r.status}
                  </Chip>
                ))}
              </ChipRow>
            </div>
          )}

          <SectionLabel>Observed / Inferred HCP Sentiment</SectionLabel>
          <SentimentRow>
            {[
              { value: 'positive', emoji: '🙂', label: 'Positive' },
              { value: 'neutral', emoji: '😐', label: 'Neutral' },
              { value: 'negative', emoji: '🙁', label: 'Negative' },
            ].map((opt) => (
              <SentimentOption key={opt.value} active={formState.customer_sentiment === opt.value}>
                <RadioDot active={formState.customer_sentiment === opt.value} />
                {opt.emoji} {opt.label}
              </SentimentOption>
            ))}
          </SentimentRow>

          <SectionLabel>Outcomes</SectionLabel>
          <ReadOnlyTextarea readOnly value={formState.outcomes || ''} placeholder="Key outcomes or agreements..." />

          <SectionLabel>Follow-up Actions</SectionLabel>
          <FieldChips items={formState.follow_up_actions} emptyText="No follow-up actions logged." />

          <SaveBar>
            <SaveButton disabled={!canSave || isSaving} onClick={handleLog}>
              {isSaving ? 'Saving…' : 'Save Interaction'}
            </SaveButton>
            <ResetButton onClick={() => dispatch(resetForm())}>Clear Form</ResetButton>
          </SaveBar>

          {savedBanner && (
            <Banner onClick={() => dispatch(dismissSavedBanner())}>{savedBanner}</Banner>
          )}
          {error && <Banner tone="error">{error}</Banner>}
        </FormPanel>

        <ChatPanel>
          <ChatHeader>
            <ChatTitle>🤖 AI Assistant</ChatTitle>
            <ChatSubtitle>Log interaction details here via chat</ChatSubtitle>
          </ChatHeader>

          <ChatStream>
            {chatHistory.map((msg, i) => (
              <Bubble key={i} role={msg.role}>{msg.content}</Bubble>
            ))}
            {isSending && <TypingBubble role="assistant">Thinking…</TypingBubble>}
            <div ref={streamEndRef} />
          </ChatStream>

          <ChatInputRow onSubmit={handleSend}>
            <ChatTextarea
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              placeholder="Describe Interaction..."
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  handleSend(e);
                }
              }}
            />
            <SendButton type="submit" disabled={isSending || !draft.trim()}>
              Log
            </SendButton>
          </ChatInputRow>
        </ChatPanel>
      </Shell>
    </>
  );
}
