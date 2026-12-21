declare module "papaparse" {
  export interface ParseConfig {
    header?: boolean;
    skipEmptyLines?: boolean | "greedy";
    dynamicTyping?: boolean;
  }

  export interface ParseError {
    type: string;
    code: string;
    message: string;
    row?: number;
  }

  export interface ParseResult<T> {
    data: T[];
    errors: ParseError[];
    meta: {
      fields?: string[];
    };
  }

  const Papa: {
    parse<T = Record<string, string>>(input: string, config?: ParseConfig): ParseResult<T>;
  };

  export default Papa;
}
