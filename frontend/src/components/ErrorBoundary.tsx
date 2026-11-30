import { Component, type ErrorInfo, type ReactNode } from 'react'

interface ErrorBoundaryProps {
  children: ReactNode
}

interface ErrorBoundaryState {
  error: Error | null
}

/**
 * What the page shows when rendering throws: the reason and a way back.
 *
 * Without it React unmounts everything and leaves an empty dark page, which
 * reads as a hang. Nothing on the server is affected by a rendering error, so
 * reloading is safe: the chat is resumed from its record and running tasks
 * carry on.
 */
export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = { error: null }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { error }
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('The workspace could not be drawn:', error, info.componentStack)
  }

  render() {
    const { error } = this.state
    if (!error) return this.props.children
    return (
      <div className="login">
        <div className="modal confirm-dialog" role="alert">
          <h3>The workspace could not be shown</h3>
          <p>Your files, chats and running tasks are not affected. Reload to continue.</p>
          <p className="crash-detail">{error.message || String(error)}</p>
          <div className="modal-actions">
            <button type="button" className="btn-primary" autoFocus onClick={() => window.location.reload()}>
              Reload
            </button>
          </div>
        </div>
      </div>
    )
  }
}
