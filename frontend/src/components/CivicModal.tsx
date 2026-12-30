import { useEffect, useRef, type ReactNode } from 'react'
import { CivicIcon } from './RiderIcons'

interface CivicModalProps {
  title: string
  children: ReactNode
  onClose: () => void
}

export function CivicModal({ title, children, onClose }: CivicModalProps) {
  const ref = useRef<HTMLDialogElement>(null)

  useEffect(() => {
    const dialog = ref.current
    if (dialog && !dialog.open) {
      dialog.showModal()
    }
    return () => {
      if (dialog?.open) dialog.close()
    }
  }, [])

  return (
    <dialog
      ref={ref}
      onCancel={(e) => {
        e.preventDefault()
        onClose()
      }}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose()
      }}
      aria-labelledby="civic-dialog-title"
      className="m-auto max-h-[88dvh] w-[min(94vw,500px)] overflow-auto rounded-2xl border border-line bg-paper p-0 text-ink shadow-2xl backdrop:bg-[#182e26]/40"
    >
      <div className="p-4 sm:p-6">
        <div className="mb-4 flex items-center justify-between gap-3">
          <h2 id="civic-dialog-title" className="text-lg sm:text-xl font-bold tracking-tight text-ink">
            {title}
          </h2>
          <button
            type="button"
            aria-label="Close dialog"
            onClick={onClose}
            className="inline-flex h-10 w-10 items-center justify-center rounded-md border border-line bg-surface text-ink hover:bg-mint cursor-pointer shrink-0"
          >
            <CivicIcon name="close" size={18} />
          </button>
        </div>
        {children}
      </div>
    </dialog>
  )
}
