import { createSlice, createAsyncThunk } from '@reduxjs/toolkit';

const API_BASE = import.meta.env.VITE_API_BASE || 'http://localhost:8000';

const emptyFormState = {
  hcp_name: null,
  interaction_type: 'Meeting',
  interaction_date: null,
  interaction_time: null,
  attendees: [],
  topics_discussed: null,
  materials_shared: [],
  samples_distributed: [],
  customer_sentiment: null,
  outcomes: null,
  follow_up_actions: [],
};

// Every browser tab gets a stable session id for the lifetime of the app.
const sessionId =
  typeof window !== 'undefined'
    ? window.__CRM_SESSION_ID__ || (window.__CRM_SESSION_ID__ = crypto.randomUUID())
    : 'server-session';

export const sendChatMessage = createAsyncThunk(
  'crm/sendChatMessage',
  async (message, { getState, rejectWithValue }) => {
    const state = getState().crm;
    try {
      const response = await fetch(`${API_BASE}/api/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: state.sessionId,
          message,
          current_form_state: state.formState,
        }),
      });
      if (!response.ok) {
        const err = await response.json().catch(() => ({ detail: response.statusText }));
        return rejectWithValue(err.detail || 'Request failed');
      }
      return await response.json();
    } catch (err) {
      return rejectWithValue(err.message);
    }
  }
);

export const logInteractionToBackend = createAsyncThunk(
  'crm/logInteractionToBackend',
  async (_, { getState, rejectWithValue }) => {
    const state = getState().crm;
    try {
      const response = await fetch(`${API_BASE}/api/interactions`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: state.sessionId,
          form_state: state.formState,
        }),
      });
      if (!response.ok) {
        const err = await response.json().catch(() => ({ detail: response.statusText }));
        return rejectWithValue(err.detail || 'Request failed');
      }
      return await response.json();
    } catch (err) {
      return rejectWithValue(err.message);
    }
  }
);

const crmSlice = createSlice({
  name: 'crm',
  initialState: {
    sessionId,
    formState: emptyFormState,
    chatHistory: [
      {
        role: 'assistant',
        content:
          'Log interaction details here (e.g., "Met Dr. Smith, discussed Prodo-X efficacy, positive sentiment, shared brochure") or ask for help.',
      },
    ],
    isSending: false,
    isSaving: false,
    lastIntent: null,
    lastToolTrace: [],
    hcpLookup: null,
    complianceResults: [],
    history: null,
    error: null,
    savedBanner: null,
  },
  reducers: {
    resetForm(state) {
      state.formState = emptyFormState;
    },
    clearError(state) {
      state.error = null;
    },
    dismissSavedBanner(state) {
      state.savedBanner = null;
    },
  },
  extraReducers: (builder) => {
    builder
      .addCase(sendChatMessage.pending, (state, action) => {
        state.isSending = true;
        state.error = null;
        state.chatHistory.push({ role: 'user', content: action.meta.arg });
      })
      .addCase(sendChatMessage.fulfilled, (state, action) => {
        state.isSending = false;
        state.formState = action.payload.form_state;
        state.lastIntent = action.payload.intent;
        state.lastToolTrace = action.payload.tool_trace;
        state.hcpLookup = action.payload.hcp_lookup;
        state.complianceResults = action.payload.compliance_results || [];
        state.history = action.payload.history;
        state.chatHistory.push({ role: 'assistant', content: action.payload.assistant_reply });
      })
      .addCase(sendChatMessage.rejected, (state, action) => {
        state.isSending = false;
        state.error = action.payload || 'Something went wrong talking to the assistant.';
        state.chatHistory.push({
          role: 'assistant',
          content: "I couldn't reach the assistant service — please try again.",
        });
      })
      .addCase(logInteractionToBackend.pending, (state) => {
        state.isSaving = true;
        state.error = null;
      })
      .addCase(logInteractionToBackend.fulfilled, (state) => {
        state.isSaving = false;
        state.savedBanner = 'Interaction logged successfully.';
      })
      .addCase(logInteractionToBackend.rejected, (state, action) => {
        state.isSaving = false;
        state.error = action.payload || 'Could not save the interaction.';
      });
  },
});

export const { resetForm, clearError, dismissSavedBanner } = crmSlice.actions;
export default crmSlice.reducer;
