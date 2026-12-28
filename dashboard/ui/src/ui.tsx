import * as Dialog from "@radix-ui/react-dialog";
import { Slot } from "@radix-ui/react-slot";
import { cva, type VariantProps } from "class-variance-authority";
import { twMerge } from "tailwind-merge";
import { X } from "lucide-react";
import type { ComponentProps, ReactNode } from "react";

const variants = cva(
  "inline-flex items-center justify-center gap-2 whitespace-nowrap rounded-lg font-medium transition-colors disabled:opacity-50 disabled:pointer-events-none",
  {
    variants: {
      variant: {
        default: "bg-[#7055ed] hover:bg-[#8069fb] text-white",
        outline: "border border-line bg-panel hover:bg-white/5",
        ghost: "hover:bg-white/5 text-muted hover:text-white",
        danger: "bg-red-500/20 text-red-300 hover:bg-red-500/30",
      },
      size: {
        default: "h-9 px-3.5 text-[13px]",
        icon: "size-9",
        sm: "h-8 px-3 text-xs",
      },
    },
    defaultVariants: { variant: "outline", size: "default" },
  },
);
export function Button({
  asChild,
  variant,
  size,
  className,
  ...props
}: ComponentProps<"button"> &
  VariantProps<typeof variants> & { asChild?: boolean }) {
  const Tag = asChild ? Slot : "button";
  return (
    <Tag
      className={twMerge(variants({ variant, size }), className)}
      {...props}
    />
  );
}
export function Modal({
  title,
  description,
  close,
  children,
}: {
  title: string;
  description: string;
  close: () => void;
  children: ReactNode;
}) {
  return (
    <Dialog.Root open onOpenChange={(open) => !open && close()}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 bg-black/65 backdrop-blur-sm z-40" />
        <Dialog.Content className="fixed z-50 top-1/2 left-1/2 -translate-1/2 bg-panel rounded-2xl border border-line shadow-2xl p-6 w-[min(430px,92vw)]">
          <Dialog.Title className="font-semibold text-lg pr-7">
            {title}
          </Dialog.Title>
          <Dialog.Description className="text-muted text-sm my-4 leading-relaxed">
            {description}
          </Dialog.Description>
          {children}
          <Dialog.Close
            className="absolute right-5 top-6 text-muted"
            aria-label="Close"
          >
            <X size={19} />
          </Dialog.Close>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
